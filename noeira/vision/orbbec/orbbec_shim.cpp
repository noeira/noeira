// A flat C API over Orbbec's SDK (v2, libOrbbecSDK), sized for Mojo FFI.
//
// WHY A SHIM.  The SDK has a C API, but it returns structs by value (lens values, transforms, IMU samples),
// reports errors through an `ob_error**` that the caller must free, and delivers IMU samples on its own thread
// through a callback.  None of the three is something to do from Mojo.  This file turns them into status codes,
// caller-allocated outputs and a sample queue that is polled.
//
// THE RULES, as in `vision/opencv/opencv_shim.cpp`:
//   1. Outputs are caller-allocated; nothing is allocated across the boundary.
//   2. A camera is an opaque handle with a magic word.
//   3. No exception and no `ob_error` crosses `extern "C"`.
//   4. NO SDK NUMBER CROSSES EITHER.  Streams, pixel formats, properties and metadata fields are named by
//      the small codes below, and this file maps them to the SDK's enums BY NAME from the installed header.
//      A remembered enum value that the SDK renumbers would select another control without any error.
//
// ⚠ EVERY `nra_ob_*` NAME IS AN FFI CONTRACT with `noeira/vision/orbbec/__init__.mojo`.
//
// ⚠ THE SDK AND `/dev/video*` EXCLUDE EACH OTHER.  While a process holds the camera through the SDK, the
// kernel's uvcvideo nodes do not deliver (seen on the Orin, SDK 2.10.6, 2026-12-09).

#include <libobsensor/ObSensor.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <string>

#define NRA_OB_OK              0
#define NRA_OB_ERR_SDK        -1   // the SDK reported an error; its message is in nra_ob_last_error
#define NRA_OB_ERR_STD        -2   // std::exception
#define NRA_OB_ERR_UNKNOWN    -3
#define NRA_OB_ERR_ARG        -4   // null pointer, bad handle, unknown code
#define NRA_OB_ERR_CAPACITY   -5   // the caller's buffer is too small
#define NRA_OB_ERR_NO_FRAME   -6   // no frame set within the timeout
#define NRA_OB_ERR_NO_DEVICE  -7   // no camera, or none with that serial number
#define NRA_OB_ERR_ABSENT     -8   // the frame set has no such stream, or the frame no such metadata field

// Streams.
#define NRA_OB_COLOR          0
#define NRA_OB_DEPTH          1
#define NRA_OB_IR_LEFT        2
#define NRA_OB_IR_RIGHT       3
#define NRA_OB_ACCEL          4
#define NRA_OB_GYRO           5
#define NRA_OB_DEPTH_ALIGNED  6    // depth resampled into the colour picture AS DELIVERED (its distortion included); frames only

// Pixel formats.
#define NRA_OB_FMT_OTHER      0
#define NRA_OB_FMT_YUYV       1
#define NRA_OB_FMT_MJPG       2
#define NRA_OB_FMT_Y16        3
#define NRA_OB_FMT_Y8         4
#define NRA_OB_FMT_BGR        5
#define NRA_OB_FMT_RGB        6

#define NRA_OB_MAGIC 0x4f424e52u
#define NRA_OB_IMU_CAP 16384

static thread_local std::string g_last_error;

static void set_error(const std::string& what) { g_last_error = what; }

// An SDK error becomes a message and is freed.  True when there was one.
static bool failed(ob_error*& e, const char* what) {
    if (!e) return false;
    const char* m = ob_error_get_message(e);
    const char* f = ob_error_get_function(e);
    const char* a = ob_error_get_args(e);
    g_last_error = std::string(what) + ": " + (m ? m : "?") + " [" + (f ? f : "?") + "(" + (a ? a : "") + ")]";
    ob_delete_error(e);
    e = nullptr;
    return true;
}

static void drop(ob_error*& e) {
    if (e) { ob_delete_error(e); e = nullptr; }
}

#define NRA_OB_TRY(body)                                                        \
    try { body }                                                                \
    catch (const std::exception& ex) { set_error(ex.what()); return NRA_OB_ERR_STD; } \
    catch (...) { set_error("unknown exception"); return NRA_OB_ERR_UNKNOWN; }

// Owners that release on every path out of a function.
struct Profiles {
    ob_stream_profile_list* p = nullptr;
    ~Profiles() { if (p) { ob_error* e = nullptr; ob_delete_stream_profile_list(p, &e); drop(e); } }
};
struct Profile {
    ob_stream_profile* p = nullptr;
    ~Profile() { if (p) { ob_error* e = nullptr; ob_delete_stream_profile(p, &e); drop(e); } }
};
struct Frame {
    ob_frame* p = nullptr;
    ~Frame() { if (p) { ob_error* e = nullptr; ob_delete_frame(p, &e); drop(e); } }
};
struct Config {
    ob_config* p = nullptr;
    ~Config() { if (p) { ob_error* e = nullptr; ob_delete_config(p, &e); drop(e); } }
};

struct ImuSample {
    int64_t t_device_us;
    int64_t t_system_us;
    float x, y, z, temperature;
};

struct Cam {
    uint32_t magic = NRA_OB_MAGIC;
    ob_device* dev = nullptr;
    ob_pipeline* pipe = nullptr;      // colour, depth, infrared
    ob_pipeline* imu = nullptr;       // accelerometer and gyro, on the SDK's thread
    ob_filter* align = nullptr;
    ob_frame* set = nullptr;          // the frame set `nra_ob_wait` last took
    ob_frame* aligned = nullptr;      // the same after alignment, made on first request
    bool streaming = false;
    bool imu_on = false;
    std::mutex mu;
    std::deque<ImuSample> accel, gyro;
    int64_t accel_dropped = 0, gyro_dropped = 0;
};

static Cam* cam_of(void* h) {
    Cam* c = static_cast<Cam*>(h);
    if (!c || c->magic != NRA_OB_MAGIC) { set_error("not an open camera"); return nullptr; }
    return c;
}

// ─── the SDK's one context ──────────────────────────────────────────────────
//
// ⚠ A DEVICE DIES WITH ITS CONTEXT (Python: "NULL pointer passed for argument deviceMgr" once the context was
// collected).  One context is made on first use and kept for the life of the process.
//
// ⚠ THE SDK WRITES `Log/OrbbecSDK.log.txt` IN THE WORKING DIRECTORY unless told not to before the context
// exists.  File logging is turned off here; the console shows errors only (at "warnings" every open prints a
// dozen lines about presets and unsupported properties).
static ob_context* g_ctx = nullptr;
static std::mutex g_ctx_mu;
static int g_console_severity = OB_LOG_SEVERITY_ERROR;

static int32_t context(ob_context** out) {
    std::lock_guard<std::mutex> lock(g_ctx_mu);
    if (!g_ctx) {
        ob_error* err = nullptr;
        ob_set_logger_to_file(OB_LOG_SEVERITY_OFF, "", &err);
        drop(err);
        ob_set_logger_to_console(static_cast<ob_log_severity>(g_console_severity), &err);
        drop(err);
        g_ctx = ob_create_context(&err);
        if (failed(err, "create context")) return NRA_OB_ERR_SDK;
        if (!g_ctx) { set_error("create context: null"); return NRA_OB_ERR_SDK; }
    }
    *out = g_ctx;
    return NRA_OB_OK;
}

// ─── code tables ────────────────────────────────────────────────────────────

static bool sensor_of(int32_t stream, ob_sensor_type* out) {
    switch (stream) {
    case NRA_OB_COLOR:    *out = OB_SENSOR_COLOR; return true;
    case NRA_OB_DEPTH:    *out = OB_SENSOR_DEPTH; return true;
    case NRA_OB_IR_LEFT:  *out = OB_SENSOR_IR_LEFT; return true;
    case NRA_OB_IR_RIGHT: *out = OB_SENSOR_IR_RIGHT; return true;
    case NRA_OB_ACCEL:    *out = OB_SENSOR_ACCEL; return true;
    case NRA_OB_GYRO:     *out = OB_SENSOR_GYRO; return true;
    }
    return false;
}

static int32_t format_code(ob_format f) {
    switch (f) {
    case OB_FORMAT_YUYV: return NRA_OB_FMT_YUYV;
    case OB_FORMAT_MJPG: return NRA_OB_FMT_MJPG;
    case OB_FORMAT_Y16:  return NRA_OB_FMT_Y16;
    case OB_FORMAT_Z16:  return NRA_OB_FMT_Y16;
    case OB_FORMAT_Y8:   return NRA_OB_FMT_Y8;
    case OB_FORMAT_BGR:  return NRA_OB_FMT_BGR;
    case OB_FORMAT_RGB:  return NRA_OB_FMT_RGB;
    default:             return NRA_OB_FMT_OTHER;
    }
}

static bool format_of(int32_t code, ob_format* out) {
    switch (code) {
    case NRA_OB_FMT_YUYV: *out = OB_FORMAT_YUYV; return true;
    case NRA_OB_FMT_MJPG: *out = OB_FORMAT_MJPG; return true;
    case NRA_OB_FMT_Y16:  *out = OB_FORMAT_Y16; return true;
    case NRA_OB_FMT_Y8:   *out = OB_FORMAT_Y8; return true;
    case NRA_OB_FMT_BGR:  *out = OB_FORMAT_BGR; return true;
    case NRA_OB_FMT_RGB:  *out = OB_FORMAT_RGB; return true;
    }
    return false;
}

static const char* distortion_name(OBCameraDistortionModel m) {
    switch (m) {
    case OB_DISTORTION_NONE:                   return "none";
    case OB_DISTORTION_MODIFIED_BROWN_CONRADY: return "modified_brown_conrady";
    case OB_DISTORTION_INVERSE_BROWN_CONRADY:  return "inverse_brown_conrady";
    case OB_DISTORTION_BROWN_CONRADY:          return "brown_conrady";
    case OB_DISTORTION_BROWN_CONRADY_K6:       return "brown_conrady_k6";
    case OB_DISTORTION_KANNALA_BRANDT4:        return "kannala_brandt4";
    }
    return "unknown";
}

// Properties.  kind: 0 bool, 1 int, 2 float.
struct Prop { ob_property_id id; int kind; };
static bool prop_of(int32_t code, Prop* out) {
    switch (code) {
    case 0:  *out = {OB_PROP_COLOR_AUTO_EXPOSURE_BOOL, 0}; return true;
    case 1:  *out = {OB_PROP_COLOR_EXPOSURE_INT, 1}; return true;
    case 2:  *out = {OB_PROP_COLOR_GAIN_INT, 1}; return true;
    case 3:  *out = {OB_PROP_COLOR_AUTO_WHITE_BALANCE_BOOL, 0}; return true;
    case 4:  *out = {OB_PROP_COLOR_WHITE_BALANCE_INT, 1}; return true;
    case 5:  *out = {OB_PROP_DEPTH_AUTO_EXPOSURE_BOOL, 0}; return true;
    case 6:  *out = {OB_PROP_DEPTH_EXPOSURE_INT, 1}; return true;
    case 7:  *out = {OB_PROP_DEPTH_GAIN_INT, 1}; return true;
    case 8:  *out = {OB_PROP_LASER_CONTROL_INT, 1}; return true;
    case 9:  *out = {OB_PROP_LASER_POWER_LEVEL_CONTROL_INT, 1}; return true;
    case 10: *out = {OB_PROP_DEPTH_UNIT_FLEXIBLE_ADJUSTMENT_FLOAT, 2}; return true;
    case 11: *out = {OB_PROP_COLOR_POWER_LINE_FREQUENCY_INT, 1}; return true;
    case 12: *out = {OB_PROP_COLOR_AUTO_EXPOSURE_PRIORITY_INT, 1}; return true;
    case 13: *out = {OB_PROP_COLOR_BRIGHTNESS_INT, 1}; return true;
    }
    return false;
}

static bool meta_of(int32_t code, ob_frame_metadata_type* out) {
    switch (code) {
    case 0:  *out = OB_FRAME_METADATA_TYPE_TIMESTAMP; return true;
    case 1:  *out = OB_FRAME_METADATA_TYPE_SENSOR_TIMESTAMP; return true;
    case 2:  *out = OB_FRAME_METADATA_TYPE_FRAME_NUMBER; return true;
    case 3:  *out = OB_FRAME_METADATA_TYPE_AUTO_EXPOSURE; return true;
    case 4:  *out = OB_FRAME_METADATA_TYPE_EXPOSURE; return true;
    case 5:  *out = OB_FRAME_METADATA_TYPE_GAIN; return true;
    case 6:  *out = OB_FRAME_METADATA_TYPE_AUTO_WHITE_BALANCE; return true;
    case 7:  *out = OB_FRAME_METADATA_TYPE_WHITE_BALANCE; return true;
    case 8:  *out = OB_FRAME_METADATA_TYPE_ACTUAL_FRAME_RATE; return true;
    case 9:  *out = OB_FRAME_METADATA_TYPE_LASER_POWER; return true;
    case 10: *out = OB_FRAME_METADATA_TYPE_LASER_POWER_LEVEL; return true;
    case 11: *out = OB_FRAME_METADATA_TYPE_LASER_STATUS; return true;
    }
    return false;
}

static bool rate_of(int32_t hz, OB_SAMPLE_RATE* out) {
    switch (hz) {
    case 100: *out = OB_SAMPLE_RATE_100_HZ; return true;
    case 200: *out = OB_SAMPLE_RATE_200_HZ; return true;
    case 500: *out = OB_SAMPLE_RATE_500_HZ; return true;
    }
    return false;
}

static void put(char* buf, int32_t cap, const char* s) {
    if (!buf || cap <= 0) return;
    std::snprintf(buf, static_cast<size_t>(cap), "%s", s ? s : "");
}

// A stream's profile: the size asked for (0 = the SDK's first), any format and rate.
static int32_t profile_of(Cam* c, int32_t stream, int32_t w, int32_t h, Profile* out) {
    ob_sensor_type sensor;
    if (!sensor_of(stream, &sensor)) { set_error("unknown stream"); return NRA_OB_ERR_ARG; }
    ob_error* err = nullptr;
    Profiles list;
    list.p = ob_pipeline_get_stream_profile_list(c->pipe, sensor, &err);
    if (failed(err, "stream profile list")) return NRA_OB_ERR_SDK;
    if (stream == NRA_OB_ACCEL || stream == NRA_OB_GYRO)
        out->p = ob_stream_profile_list_get_profile(list.p, 0, &err);
    else
        out->p = ob_stream_profile_list_get_video_stream_profile(list.p, w, h, OB_FORMAT_ANY, OB_FPS_ANY, &err);
    if (failed(err, "stream profile")) return NRA_OB_ERR_SDK;
    if (!out->p) { set_error("no such stream profile"); return NRA_OB_ERR_ABSENT; }
    return NRA_OB_OK;
}

static void release_frames(Cam* c) {
    ob_error* err = nullptr;
    if (c->aligned) { ob_delete_frame(c->aligned, &err); drop(err); c->aligned = nullptr; }
    if (c->set) { ob_delete_frame(c->set, &err); drop(err); c->set = nullptr; }
}

// The IMU pipeline's callback, on the SDK's thread.  It owns the frame set it is given.
static void on_imu(ob_frame* frameset, void* user) {
    Cam* c = static_cast<Cam*>(user);
    ob_error* err = nullptr;
    if (!frameset) return;
    for (int kind = 0; kind < 2 && c && c->magic == NRA_OB_MAGIC; ++kind) {
        Frame f;
        f.p = ob_frameset_get_frame(frameset, kind == 0 ? OB_FRAME_ACCEL : OB_FRAME_GYRO, &err);
        drop(err);
        if (!f.p) continue;
        ImuSample s{};
        ob_float_3d v = kind == 0 ? ob_accel_frame_get_value(f.p, &err) : ob_gyro_frame_get_value(f.p, &err);
        drop(err);
        s.x = v.x; s.y = v.y; s.z = v.z;
        s.temperature = kind == 0 ? ob_accel_frame_get_temperature(f.p, &err) : ob_gyro_frame_get_temperature(f.p, &err);
        drop(err);
        s.t_device_us = static_cast<int64_t>(ob_frame_get_timestamp_us(f.p, &err));
        drop(err);
        s.t_system_us = static_cast<int64_t>(ob_frame_get_system_timestamp_us(f.p, &err));
        drop(err);
        std::lock_guard<std::mutex> lock(c->mu);
        std::deque<ImuSample>& q = kind == 0 ? c->accel : c->gyro;
        if (q.size() >= NRA_OB_IMU_CAP) {
            q.pop_front();
            (kind == 0 ? c->accel_dropped : c->gyro_dropped) += 1;
        }
        q.push_back(s);
    }
    ob_delete_frame(frameset, &err);
    drop(err);
}

extern "C" {

const char* nra_ob_last_error(void) { return g_last_error.c_str(); }

int32_t nra_ob_version(int32_t* major, int32_t* minor, int32_t* patch) {
    if (!major || !minor || !patch) return NRA_OB_ERR_ARG;
    *major = ob_get_major_version();
    *minor = ob_get_minor_version();
    *patch = ob_get_patch_version();
    return NRA_OB_OK;
}

// 0 debug, 1 info, 2 warnings, 3 errors (the default), 4 fatal, 5 nothing.  Before or after the first open.
int32_t nra_ob_console_log(int32_t level) {
    static const ob_log_severity table[6] = {OB_LOG_SEVERITY_DEBUG, OB_LOG_SEVERITY_INFO, OB_LOG_SEVERITY_WARN,
                                             OB_LOG_SEVERITY_ERROR, OB_LOG_SEVERITY_FATAL, OB_LOG_SEVERITY_OFF};
    if (level < 0 || level > 5) return NRA_OB_ERR_ARG;
    std::lock_guard<std::mutex> lock(g_ctx_mu);
    g_console_severity = table[level];
    if (g_ctx) {
        ob_error* err = nullptr;
        ob_set_logger_to_console(table[level], &err);
        if (failed(err, "console log")) return NRA_OB_ERR_SDK;
    }
    return NRA_OB_OK;
}

int32_t nra_ob_device_count(int32_t* count) {
    if (!count) return NRA_OB_ERR_ARG;
    NRA_OB_TRY({
        ob_context* ctx = nullptr;
        int32_t st = context(&ctx);
        if (st != NRA_OB_OK) return st;
        ob_error* err = nullptr;
        ob_device_list* list = ob_query_device_list(ctx, &err);
        if (failed(err, "query devices")) return NRA_OB_ERR_SDK;
        *count = static_cast<int32_t>(ob_device_list_get_count(list, &err));
        bool bad = failed(err, "device count");
        ob_delete_device_list(list, &err);
        drop(err);
        return bad ? NRA_OB_ERR_SDK : NRA_OB_OK;
    })
}

// Opens the camera with that serial number, or the first one when `serial` is empty.
int32_t nra_ob_open(const char* serial, void** out) {
    if (!out) return NRA_OB_ERR_ARG;
    *out = nullptr;
    NRA_OB_TRY({
        ob_context* ctx = nullptr;
        int32_t st = context(&ctx);
        if (st != NRA_OB_OK) return st;
        ob_error* err = nullptr;
        ob_device_list* list = ob_query_device_list(ctx, &err);
        if (failed(err, "query devices")) return NRA_OB_ERR_SDK;
        uint32_t n = ob_device_list_get_count(list, &err);
        drop(err);
        ob_device* dev = nullptr;
        if (n > 0) {
            if (serial && serial[0])
                dev = ob_device_list_get_device_by_serial_number(list, serial, &err);
            else
                dev = ob_device_list_get_device(list, 0, &err);
        }
        bool bad = failed(err, "open device");
        ob_error* e2 = nullptr;
        ob_delete_device_list(list, &e2);
        drop(e2);
        if (n == 0) { set_error("no Orbbec camera found"); return NRA_OB_ERR_NO_DEVICE; }
        if (bad || !dev) {
            if (!bad) set_error("no camera with that serial number");
            return NRA_OB_ERR_NO_DEVICE;
        }
        Cam* c = new Cam();
        c->dev = dev;
        c->pipe = ob_create_pipeline_with_device(dev, &err);
        if (failed(err, "create pipeline") || !c->pipe) {
            ob_delete_device(dev, &e2);
            drop(e2);
            c->magic = 0;
            delete c;
            return NRA_OB_ERR_SDK;
        }
        *out = c;
        return NRA_OB_OK;
    })
}

int32_t nra_ob_stop(void* h);

int32_t nra_ob_close(void* h) {
    Cam* c = cam_of(h);
    if (!c) return NRA_OB_ERR_ARG;
    NRA_OB_TRY({
        nra_ob_stop(h);
        ob_error* err = nullptr;
        if (c->pipe) { ob_delete_pipeline(c->pipe, &err); drop(err); }
        if (c->dev) { ob_delete_device(c->dev, &err); drop(err); }
        c->magic = 0;
        delete c;
        return NRA_OB_OK;
    })
}

// what: 0 name, 1 serial number, 2 firmware, 3 hardware, 4 connection, 5 chip.
int32_t nra_ob_info(void* h, int32_t what, char* buf, int32_t cap) {
    Cam* c = cam_of(h);
    if (!c || !buf || cap <= 0) return NRA_OB_ERR_ARG;
    NRA_OB_TRY({
        ob_error* err = nullptr;
        ob_device_info* info = ob_device_get_device_info(c->dev, &err);
        if (failed(err, "device info")) return NRA_OB_ERR_SDK;
        const char* s = nullptr;
        switch (what) {
        case 0: s = ob_device_info_get_name(info, &err); break;
        case 1: s = ob_device_info_get_serial_number(info, &err); break;
        case 2: s = ob_device_info_get_firmware_version(info, &err); break;
        case 3: s = ob_device_info_get_hardware_version(info, &err); break;
        case 4: s = ob_device_info_get_connection_type(info, &err); break;
        case 5: s = ob_device_info_get_asicName(info, &err); break;
        default: break;
        }
        bool bad = failed(err, "device info field");
        put(buf, cap, s);
        ob_delete_device_info(info, &err);
        drop(err);
        if (what < 0 || what > 5) return NRA_OB_ERR_ARG;
        return bad ? NRA_OB_ERR_SDK : NRA_OB_OK;
    })
}

int32_t nra_ob_mode_count(void* h, int32_t stream, int32_t* count) {
    Cam* c = cam_of(h);
    ob_sensor_type sensor;
    if (!c || !count || !sensor_of(stream, &sensor) || stream >= NRA_OB_ACCEL) return NRA_OB_ERR_ARG;
    NRA_OB_TRY({
        ob_error* err = nullptr;
        Profiles list;
        list.p = ob_pipeline_get_stream_profile_list(c->pipe, sensor, &err);
        if (failed(err, "stream profile list")) return NRA_OB_ERR_SDK;
        *count = static_cast<int32_t>(ob_stream_profile_list_get_count(list.p, &err));
        if (failed(err, "stream profile count")) return NRA_OB_ERR_SDK;
        return NRA_OB_OK;
    })
}

int32_t nra_ob_mode(void* h, int32_t stream, int32_t index, int32_t* width, int32_t* height, int32_t* fps,
                    int32_t* format) {
    Cam* c = cam_of(h);
    ob_sensor_type sensor;
    if (!c || !width || !height || !fps || !format || !sensor_of(stream, &sensor) || stream >= NRA_OB_ACCEL)
        return NRA_OB_ERR_ARG;
    NRA_OB_TRY({
        ob_error* err = nullptr;
        Profiles list;
        list.p = ob_pipeline_get_stream_profile_list(c->pipe, sensor, &err);
        if (failed(err, "stream profile list")) return NRA_OB_ERR_SDK;
        Profile p;
        p.p = ob_stream_profile_list_get_profile(list.p, index, &err);
        if (failed(err, "stream profile")) return NRA_OB_ERR_SDK;
        *width = static_cast<int32_t>(ob_video_stream_profile_get_width(p.p, &err));
        if (failed(err, "profile width")) return NRA_OB_ERR_SDK;
        *height = static_cast<int32_t>(ob_video_stream_profile_get_height(p.p, &err));
        if (failed(err, "profile height")) return NRA_OB_ERR_SDK;
        *fps = static_cast<int32_t>(ob_video_stream_profile_get_fps(p.p, &err));
        if (failed(err, "profile rate")) return NRA_OB_ERR_SDK;
        *format = format_code(ob_stream_profile_get_format(p.p, &err));
        if (failed(err, "profile format")) return NRA_OB_ERR_SDK;
        return NRA_OB_OK;
    })
}

// The camera's own lens values for a stream at a size.
// out12: fx fy cx cy k1 k2 k3 k4 k5 k6 p1 p2.  `model` gets the distortion model's name.
int32_t nra_ob_lens(void* h, int32_t stream, int32_t width, int32_t height, double* out12, char* model,
                    int32_t model_cap) {
    Cam* c = cam_of(h);
    if (!c || !out12 || stream < NRA_OB_COLOR || stream > NRA_OB_IR_RIGHT || width <= 0 || height <= 0)
        return NRA_OB_ERR_ARG;
    NRA_OB_TRY({
        Profile p;
        int32_t st = profile_of(c, stream, width, height, &p);
        if (st != NRA_OB_OK) return st;
        ob_error* err = nullptr;
        ob_camera_intrinsic k = ob_video_stream_profile_get_intrinsic(p.p, &err);
        if (failed(err, "intrinsic")) return NRA_OB_ERR_SDK;
        ob_camera_distortion d = ob_video_stream_profile_get_distortion(p.p, &err);
        if (failed(err, "distortion")) return NRA_OB_ERR_SDK;
        if (k.width != width || k.height != height) {
            set_error("the lens values returned are for another size");
            return NRA_OB_ERR_ABSENT;
        }
        out12[0] = k.fx; out12[1] = k.fy; out12[2] = k.cx; out12[3] = k.cy;
        out12[4] = d.k1; out12[5] = d.k2; out12[6] = d.k3; out12[7] = d.k4; out12[8] = d.k5; out12[9] = d.k6;
        out12[10] = d.p1; out12[11] = d.p2;
        put(model, model_cap, distortion_name(d.model));
        return NRA_OB_OK;
    })
}

// The transform that takes a point from one stream's frame to another's: p_to = R p_from + t.
// rot9 row-major, trans3 in millimetres.
int32_t nra_ob_extrinsic(void* h, int32_t from, int32_t to, double* rot9, double* trans3) {
    Cam* c = cam_of(h);
    if (!c || !rot9 || !trans3) return NRA_OB_ERR_ARG;
    NRA_OB_TRY({
        Profile a;
        Profile b;
        int32_t st = profile_of(c, from, 0, 0, &a);
        if (st != NRA_OB_OK) return st;
        st = profile_of(c, to, 0, 0, &b);
        if (st != NRA_OB_OK) return st;
        ob_error* err = nullptr;
        ob_extrinsic x = ob_stream_profile_get_extrinsic_to(a.p, b.p, &err);
        if (failed(err, "extrinsic")) return NRA_OB_ERR_SDK;
        for (int i = 0; i < 9; ++i) rot9[i] = x.rot[i];
        for (int i = 0; i < 3; ++i) trans3[i] = x.trans[i];
        return NRA_OB_OK;
    })
}

int32_t nra_ob_get_prop(void* h, int32_t prop, double* value) {
    Cam* c = cam_of(h);
    Prop p;
    if (!c || !value || !prop_of(prop, &p)) return NRA_OB_ERR_ARG;
    NRA_OB_TRY({
        ob_error* err = nullptr;
        if (p.kind == 0) *value = ob_device_get_bool_property(c->dev, p.id, &err) ? 1.0 : 0.0;
        else if (p.kind == 1) *value = ob_device_get_int_property(c->dev, p.id, &err);
        else *value = ob_device_get_float_property(c->dev, p.id, &err);
        if (failed(err, "get property")) return NRA_OB_ERR_SDK;
        return NRA_OB_OK;
    })
}

int32_t nra_ob_set_prop(void* h, int32_t prop, double value) {
    Cam* c = cam_of(h);
    Prop p;
    if (!c || !prop_of(prop, &p)) return NRA_OB_ERR_ARG;
    NRA_OB_TRY({
        ob_error* err = nullptr;
        if (p.kind == 0) ob_device_set_bool_property(c->dev, p.id, value != 0.0, &err);
        else if (p.kind == 1) ob_device_set_int_property(c->dev, p.id, static_cast<int32_t>(value < 0 ? value - 0.5 : value + 0.5), &err);
        else ob_device_set_float_property(c->dev, p.id, static_cast<float>(value), &err);
        if (failed(err, "set property")) return NRA_OB_ERR_SDK;
        return NRA_OB_OK;
    })
}

// out4: min max step default.
int32_t nra_ob_prop_range(void* h, int32_t prop, double* out4) {
    Cam* c = cam_of(h);
    Prop p;
    if (!c || !out4 || !prop_of(prop, &p)) return NRA_OB_ERR_ARG;
    NRA_OB_TRY({
        ob_error* err = nullptr;
        if (p.kind == 0) {
            ob_bool_property_range r = ob_device_get_bool_property_range(c->dev, p.id, &err);
            out4[0] = r.min; out4[1] = r.max; out4[2] = r.step; out4[3] = r.def;
        } else if (p.kind == 1) {
            ob_int_property_range r = ob_device_get_int_property_range(c->dev, p.id, &err);
            out4[0] = r.min; out4[1] = r.max; out4[2] = r.step; out4[3] = r.def;
        } else {
            ob_float_property_range r = ob_device_get_float_property_range(c->dev, p.id, &err);
            out4[0] = r.min; out4[1] = r.max; out4[2] = r.step; out4[3] = r.def;
        }
        if (failed(err, "property range")) return NRA_OB_ERR_SDK;
        return NRA_OB_OK;
    })
}

// Starts the streams.  A width of 0 leaves that stream off.  Depth is 16-bit; both infrared cameras come
// together, 8-bit.  `sync` asks the SDK for frame sets whose frames match in time.  `imu_hz` is 0 (off), 100,
// 200 or 500: accelerometer and gyro are then queued for `nra_ob_imu_drain`.
// A frame set is only delivered when it holds every video stream asked for.
int32_t nra_ob_start(void* h, int32_t color_w, int32_t color_h, int32_t color_fps, int32_t color_format,
                     int32_t depth_w, int32_t depth_h, int32_t depth_fps, int32_t ir_w, int32_t ir_h,
                     int32_t ir_fps, int32_t sync, int32_t imu_hz) {
    Cam* c = cam_of(h);
    if (!c) return NRA_OB_ERR_ARG;
    if (c->streaming || c->imu_on) { set_error("already started"); return NRA_OB_ERR_ARG; }
    ob_format cf = OB_FORMAT_YUYV;
    if (color_w > 0 && !format_of(color_format, &cf)) { set_error("unknown colour format"); return NRA_OB_ERR_ARG; }
    OB_SAMPLE_RATE rate = OB_SAMPLE_RATE_200_HZ;
    if (imu_hz != 0 && !rate_of(imu_hz, &rate)) { set_error("IMU rate must be 0, 100, 200 or 500"); return NRA_OB_ERR_ARG; }
    NRA_OB_TRY({
        ob_error* err = nullptr;
        if (color_w > 0 || depth_w > 0 || ir_w > 0) {
            Config cfg;
            cfg.p = ob_create_config(&err);
            if (failed(err, "create config")) return NRA_OB_ERR_SDK;
            if (color_w > 0) {
                ob_config_enable_video_stream(cfg.p, OB_STREAM_COLOR, color_w, color_h, color_fps, cf, &err);
                if (failed(err, "enable colour")) return NRA_OB_ERR_SDK;
            }
            if (depth_w > 0) {
                ob_config_enable_video_stream(cfg.p, OB_STREAM_DEPTH, depth_w, depth_h, depth_fps, OB_FORMAT_Y16, &err);
                if (failed(err, "enable depth")) return NRA_OB_ERR_SDK;
            }
            if (ir_w > 0) {
                ob_config_enable_video_stream(cfg.p, OB_STREAM_IR_LEFT, ir_w, ir_h, ir_fps, OB_FORMAT_Y8, &err);
                if (failed(err, "enable left infrared")) return NRA_OB_ERR_SDK;
                ob_config_enable_video_stream(cfg.p, OB_STREAM_IR_RIGHT, ir_w, ir_h, ir_fps, OB_FORMAT_Y8, &err);
                if (failed(err, "enable right infrared")) return NRA_OB_ERR_SDK;
            }
            ob_config_set_frame_aggregate_output_mode(cfg.p, OB_FRAME_AGGREGATE_OUTPUT_ALL_TYPE_FRAME_REQUIRE, &err);
            if (failed(err, "frame aggregation")) return NRA_OB_ERR_SDK;
            if (sync) ob_pipeline_enable_frame_sync(c->pipe, &err);
            else ob_pipeline_disable_frame_sync(c->pipe, &err);
            if (failed(err, "frame sync")) return NRA_OB_ERR_SDK;
            ob_pipeline_start_with_config(c->pipe, cfg.p, &err);
            if (failed(err, "start streams")) return NRA_OB_ERR_SDK;
            c->streaming = true;
        }
        if (imu_hz != 0) {
            c->imu = ob_create_pipeline_with_device(c->dev, &err);
            if (failed(err, "create IMU pipeline")) { nra_ob_stop(h); return NRA_OB_ERR_SDK; }
            Config cfg;
            cfg.p = ob_create_config(&err);
            if (failed(err, "create IMU config")) { nra_ob_stop(h); return NRA_OB_ERR_SDK; }
            ob_config_enable_accel_stream(cfg.p, OB_ACCEL_FULL_SCALE_RANGE_ANY, rate, &err);
            if (failed(err, "enable accelerometer")) { std::string m = g_last_error; nra_ob_stop(h); set_error(m); return NRA_OB_ERR_SDK; }
            ob_config_enable_gyro_stream(cfg.p, OB_GYRO_FULL_SCALE_RANGE_ANY, rate, &err);
            if (failed(err, "enable gyro")) { std::string m = g_last_error; nra_ob_stop(h); set_error(m); return NRA_OB_ERR_SDK; }
            ob_pipeline_start_with_callback(c->imu, cfg.p, on_imu, c, &err);
            if (failed(err, "start IMU")) { std::string m = g_last_error; nra_ob_stop(h); set_error(m); return NRA_OB_ERR_SDK; }
            c->imu_on = true;
        }
        return NRA_OB_OK;
    })
}

int32_t nra_ob_stop(void* h) {
    Cam* c = cam_of(h);
    if (!c) return NRA_OB_ERR_ARG;
    NRA_OB_TRY({
        ob_error* err = nullptr;
        // The IMU pipeline first: its callback must have returned for good before the queues are touched.
        if (c->imu) {
            if (c->imu_on) { ob_pipeline_stop(c->imu, &err); drop(err); }
            ob_delete_pipeline(c->imu, &err);
            drop(err);
            c->imu = nullptr;
            c->imu_on = false;
        }
        if (c->streaming) { ob_pipeline_stop(c->pipe, &err); drop(err); c->streaming = false; }
        release_frames(c);
        if (c->align) { ob_delete_filter(c->align, &err); drop(err); c->align = nullptr; }
        {
            std::lock_guard<std::mutex> lock(c->mu);
            c->accel.clear();
            c->gyro.clear();
        }
        return NRA_OB_OK;
    })
}

// Takes the next frame set and holds it until the next call.  NRA_OB_ERR_NO_FRAME when none came in time.
int32_t nra_ob_wait(void* h, int32_t timeout_ms) {
    Cam* c = cam_of(h);
    if (!c || timeout_ms < 0) return NRA_OB_ERR_ARG;
    if (!c->streaming) { set_error("no video stream started"); return NRA_OB_ERR_ARG; }
    NRA_OB_TRY({
        ob_error* err = nullptr;
        ob_frame* fs = ob_pipeline_wait_for_frameset(c->pipe, static_cast<uint32_t>(timeout_ms), &err);
        if (failed(err, "wait for frames")) return NRA_OB_ERR_SDK;
        if (!fs) { set_error("no frame set within the timeout"); return NRA_OB_ERR_NO_FRAME; }
        release_frames(c);
        c->set = fs;
        return NRA_OB_OK;
    })
}

// Throws away the frame sets already queued, so that the next `nra_ob_wait` returns one taken after this call
// (up to a frame the SDK was assembling).  `dropped` gets how many were thrown away.
int32_t nra_ob_flush(void* h, int32_t* dropped) {
    Cam* c = cam_of(h);
    if (!c || !dropped) return NRA_OB_ERR_ARG;
    if (!c->streaming) { set_error("no video stream started"); return NRA_OB_ERR_ARG; }
    NRA_OB_TRY({
        *dropped = 0;
        for (int i = 0; i < 256; ++i) {
            ob_error* err = nullptr;
            ob_frame* fs = ob_pipeline_wait_for_frameset(c->pipe, 1, &err);
            if (err) { drop(err); break; }
            if (!fs) break;
            ob_delete_frame(fs, &err);
            drop(err);
            *dropped += 1;
        }
        return NRA_OB_OK;
    })
}

// A frame of the held set: a new reference the caller's `Frame` releases.
static int32_t frame_of(Cam* c, int32_t stream, Frame* out) {
    if (!c->set) { set_error("no frame set held: call wait first"); return NRA_OB_ERR_ARG; }
    ob_error* err = nullptr;
    ob_frame* from = c->set;
    ob_frame_type type;
    switch (stream) {
    case NRA_OB_COLOR:    type = OB_FRAME_COLOR; break;
    case NRA_OB_DEPTH:    type = OB_FRAME_DEPTH; break;
    case NRA_OB_IR_LEFT:  type = OB_FRAME_IR_LEFT; break;
    case NRA_OB_IR_RIGHT: type = OB_FRAME_IR_RIGHT; break;
    case NRA_OB_DEPTH_ALIGNED:
        type = OB_FRAME_DEPTH;
        if (!c->aligned) {
            if (!c->align) {
                c->align = ob_create_filter("Align", &err);
                if (failed(err, "create the align filter")) return NRA_OB_ERR_SDK;
                ob_filter_set_config_value(c->align, "AlignType", static_cast<double>(OB_STREAM_COLOR), &err);
                if (failed(err, "set the align filter")) return NRA_OB_ERR_SDK;
                // The filter's default leaves the colour lens's distortion OUT: its output is then an ideal
                // pinhole image, up to 6 pixels away from the colour picture at the corners of a 336L
                // (measured 2026-12-09).  With this on, a depth pixel is the colour pixel at the same place.
                ob_filter_set_config_value(c->align, "TargetDistortion", 1.0, &err);
                if (failed(err, "ask the align filter for the colour lens's distortion")) return NRA_OB_ERR_SDK;
                const double took = ob_filter_get_config_value(c->align, "TargetDistortion", &err);
                if (failed(err, "read the align filter back")) return NRA_OB_ERR_SDK;
                if (took != 1.0) { set_error("the align filter did not take TargetDistortion"); return NRA_OB_ERR_SDK; }
            }
            c->aligned = ob_filter_process(c->align, c->set, &err);
            if (failed(err, "align depth to colour")) return NRA_OB_ERR_SDK;
            if (!c->aligned) { set_error("the align filter returned nothing"); return NRA_OB_ERR_ABSENT; }
        }
        from = c->aligned;
        break;
    default:
        set_error("unknown stream");
        return NRA_OB_ERR_ARG;
    }
    out->p = ob_frameset_get_frame(from, type, &err);
    if (failed(err, "frame of the set")) return NRA_OB_ERR_SDK;
    if (!out->p) { set_error("the frame set has no such stream"); return NRA_OB_ERR_ABSENT; }
    return NRA_OB_OK;
}

// ints6: width height format bytes index (the device's frame counter) bits (valid bits per pixel).
// times3: device clock, host clock at arrival, device clock mapped to the host's ("global"; 0 when off), in us.
// scale: millimetres per unit for a depth frame, 0 otherwise.
int32_t nra_ob_frame_info(void* h, int32_t stream, int64_t* ints6, int64_t* times3, double* scale) {
    Cam* c = cam_of(h);
    if (!c || !ints6 || !times3 || !scale) return NRA_OB_ERR_ARG;
    NRA_OB_TRY({
        Frame f;
        int32_t st = frame_of(c, stream, &f);
        if (st != NRA_OB_OK) return st;
        ob_error* err = nullptr;
        ints6[0] = ob_video_frame_get_width(f.p, &err);
        if (failed(err, "frame width")) return NRA_OB_ERR_SDK;
        ints6[1] = ob_video_frame_get_height(f.p, &err);
        if (failed(err, "frame height")) return NRA_OB_ERR_SDK;
        ints6[2] = format_code(ob_frame_get_format(f.p, &err));
        if (failed(err, "frame format")) return NRA_OB_ERR_SDK;
        ints6[3] = ob_frame_get_data_size(f.p, &err);
        if (failed(err, "frame size")) return NRA_OB_ERR_SDK;
        ints6[4] = static_cast<int64_t>(ob_frame_get_index(f.p, &err));
        if (failed(err, "frame index")) return NRA_OB_ERR_SDK;
        ints6[5] = ob_video_frame_get_pixel_available_bit_size(f.p, &err);
        drop(err);
        times3[0] = static_cast<int64_t>(ob_frame_get_timestamp_us(f.p, &err));
        if (failed(err, "frame time")) return NRA_OB_ERR_SDK;
        times3[1] = static_cast<int64_t>(ob_frame_get_system_timestamp_us(f.p, &err));
        if (failed(err, "frame host time")) return NRA_OB_ERR_SDK;
        times3[2] = static_cast<int64_t>(ob_frame_get_global_timestamp_us(f.p, &err));
        drop(err);
        *scale = 0.0;
        if (stream == NRA_OB_DEPTH || stream == NRA_OB_DEPTH_ALIGNED) {
            *scale = ob_depth_frame_get_value_scale(f.p, &err);
            if (failed(err, "depth scale")) return NRA_OB_ERR_SDK;
        }
        return NRA_OB_OK;
    })
}

// Copies the frame's bytes as delivered: YUYV or JPEG bytes for colour, little-endian 16-bit for depth.
int32_t nra_ob_frame_copy(void* h, int32_t stream, uint8_t* dst, int64_t cap, int64_t* bytes) {
    Cam* c = cam_of(h);
    if (!c || !dst || !bytes || cap < 0) return NRA_OB_ERR_ARG;
    NRA_OB_TRY({
        Frame f;
        int32_t st = frame_of(c, stream, &f);
        if (st != NRA_OB_OK) return st;
        ob_error* err = nullptr;
        uint32_t n = ob_frame_get_data_size(f.p, &err);
        if (failed(err, "frame size")) return NRA_OB_ERR_SDK;
        *bytes = n;
        if (static_cast<int64_t>(n) > cap) { set_error("the buffer is smaller than the frame"); return NRA_OB_ERR_CAPACITY; }
        const uint8_t* src = ob_frame_get_data(f.p, &err);
        if (failed(err, "frame data") || !src) return NRA_OB_ERR_SDK;
        std::memcpy(dst, src, n);
        return NRA_OB_OK;
    })
}

// NRA_OB_ERR_ABSENT when the frame does not carry that field.
int32_t nra_ob_frame_meta(void* h, int32_t stream, int32_t field, int64_t* value) {
    Cam* c = cam_of(h);
    ob_frame_metadata_type type;
    if (!c || !value || !meta_of(field, &type)) return NRA_OB_ERR_ARG;
    NRA_OB_TRY({
        Frame f;
        int32_t st = frame_of(c, stream, &f);
        if (st != NRA_OB_OK) return st;
        ob_error* err = nullptr;
        bool has = ob_frame_has_metadata(f.p, type, &err);
        if (failed(err, "has metadata")) return NRA_OB_ERR_SDK;
        if (!has) { set_error("the frame has no such metadata field"); return NRA_OB_ERR_ABSENT; }
        *value = ob_frame_get_metadata_value(f.p, type, &err);
        if (failed(err, "metadata value")) return NRA_OB_ERR_SDK;
        return NRA_OB_OK;
    })
}

// Asks the device to map its clock to the host's, so that frames carry a "global" time.  `supported` says
// whether this camera can.
int32_t nra_ob_global_time(void* h, int32_t on, int32_t* supported) {
    Cam* c = cam_of(h);
    if (!c || !supported) return NRA_OB_ERR_ARG;
    NRA_OB_TRY({
        ob_error* err = nullptr;
        *supported = ob_device_is_global_timestamp_supported(c->dev, &err) ? 1 : 0;
        if (failed(err, "global time support")) return NRA_OB_ERR_SDK;
        if (*supported) {
            ob_device_enable_global_timestamp(c->dev, on != 0, &err);
            if (failed(err, "global time")) return NRA_OB_ERR_SDK;
        }
        return NRA_OB_OK;
    })
}

// Takes the oldest queued samples of one kind (0 accelerometer, 1 gyro), at most `cap`.
// Six doubles a sample: device time (us), host time at arrival (us), x, y, z, temperature.
// `dropped` gets how many samples were lost to a full queue since the start.
int32_t nra_ob_imu_drain(void* h, int32_t kind, double* out, int32_t cap, int32_t* n, int64_t* dropped) {
    Cam* c = cam_of(h);
    if (!c || !out || !n || !dropped || cap < 0 || kind < 0 || kind > 1) return NRA_OB_ERR_ARG;
    NRA_OB_TRY({
        std::lock_guard<std::mutex> lock(c->mu);
        std::deque<ImuSample>& q = kind == 0 ? c->accel : c->gyro;
        int32_t k = 0;
        while (k < cap && !q.empty()) {
            const ImuSample& s = q.front();
            double* row = out + 6 * k;
            row[0] = static_cast<double>(s.t_device_us);
            row[1] = static_cast<double>(s.t_system_us);
            row[2] = s.x; row[3] = s.y; row[4] = s.z; row[5] = s.temperature;
            q.pop_front();
            ++k;
        }
        *n = k;
        *dropped = kind == 0 ? c->accel_dropped : c->gyro_dropped;
        return NRA_OB_OK;
    })
}

}  // extern "C"
