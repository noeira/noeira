#version 450
// GLSL twin of gpu_shaders.mojo:AO_FRAGMENT_MSL — keep the two in step.
// Filament's scalable ambient obscurance; the conventions are in the MSL's header.

layout(location = 0) in vec2 frag_uv;
layout(location = 0) out vec4 fragColor;

layout(std140, set = 3, binding = 0) uniform AoUniforms {
    vec4 resolution;   // this pass's target: width, height, 1 / width, 1 / height
    vec4 proj;         // xy 2 tan(fov / 2) across and up, z projection scale x radius, w 1 / the packing distance
    vec4 depth;        // view distance = y / (x - depth)
    vec4 blur;
} u;

layout(set = 2, binding = 0) uniform sampler2D depth_tex;

vec2 ao_pack(float normalized) {
    float z = clamp(normalized, 0.0, 1.0);
    float t = floor(256.0 * z);
    return vec2(t * (1.0 / 256.0), 256.0 * z - t);
}

float ao_noise(vec2 w) {
    return fract(52.9829189 * fract(dot(w, vec2(0.06711056, 0.00583715))));
}

float ao_depth_at(vec2 uvf, vec2 res) {
    ivec2 p = ivec2(floor(vec2(uvf.x, 1.0 - uvf.y) * res));
    p = clamp(p, ivec2(0), ivec2(res) - 1);
    return texelFetch(depth_tex, p, 0).r;
}

float ao_linear(float d) {
    return -u.depth.y / max(u.depth.x - d, 1.0 / 16777216.0);
}

vec3 ao_position(vec2 uvf, float z) {
    return vec3((0.5 - uvf) * u.proj.xy * z, z);
}

// The centre of the texel a depth came from — see the MSL twin.
vec2 ao_texel_uv(vec2 uvf, vec2 res) {
    vec2 p = clamp(floor(vec2(uvf.x, 1.0 - uvf.y) * res), vec2(0.0), res - 1.0);
    return vec2((p.x + 0.5) / res.x, 1.0 - (p.y + 0.5) / res.y);
}

void main() {
    vec2 res = u.resolution.xy;
    vec2 texel = u.resolution.zw;
    vec2 uvf = vec2(gl_FragCoord.x * texel.x, 1.0 - gl_FragCoord.y * texel.y);
    float depth = ao_depth_at(uvf, res);
    if (depth >= 1.0) {
        fragColor = vec4(1.0);
        return;
    }
    vec3 origin = ao_position(uvf, ao_linear(depth));

    vec2 dx = vec2(texel.x, 0.0);
    vec2 dy = vec2(0.0, texel.y);
    vec4 H = vec4(ao_depth_at(uvf - dx, res), ao_depth_at(uvf + dx, res),
                  ao_depth_at(uvf - dx * 2.0, res), ao_depth_at(uvf + dx * 2.0, res));
    vec2 he = abs((2.0 * H.xy - H.zw) - depth);
    vec3 pos_l = ao_position(uvf - dx, ao_linear(H.x));
    vec3 pos_r = ao_position(uvf + dx, ao_linear(H.y));
    vec3 dpdx = he.x < he.y ? origin - pos_l : pos_r - origin;
    vec4 Vd = vec4(ao_depth_at(uvf - dy, res), ao_depth_at(uvf + dy, res),
                   ao_depth_at(uvf - dy * 2.0, res), ao_depth_at(uvf + dy * 2.0, res));
    vec2 ve = abs((2.0 * Vd.xy - Vd.zw) - depth);
    vec3 pos_d = ao_position(uvf - dy, ao_linear(Vd.x));
    vec3 pos_u = ao_position(uvf + dy, ao_linear(Vd.y));
    vec3 dpdy = ve.x < ve.y ? origin - pos_d : pos_u - origin;
    vec3 normal = normalize(cross(dpdx, dpdy));

    const float samples = 7.0;
    const float inv_samples = 1.0 / (7.0 - 0.5);
    const float turns = 3.0;
    const float radius = 0.3;
    const float peak = 0.03;
    float noise = ao_noise(vec2(gl_FragCoord.x, res.y - gl_FragCoord.y));
    float angle0 = (6.28318530718 * 2.4) * noise;
    vec2 tap = vec2(cos(angle0), sin(angle0));
    float inc = inv_samples * turns * 6.28318530718;
    vec2 step_cs = vec2(cos(inc), sin(inc));
    float disk = -(u.proj.z / origin.z);
    float sum = 0.0;
    for (float i = 0.0; i < samples; i += 1.0) {
        float r = (i + noise + 0.5) * inv_samples;
        float ss = max(1.0, r * r * disk);
        vec2 uvs = uvf + (ss * tap) * texel;
        vec3 p = ao_position(ao_texel_uv(uvs, res), ao_linear(ao_depth_at(uvs, res)));
        vec3 v = p - origin;
        float vv = dot(v, v);
        float vn = dot(v, normal);
        float w = max(0.0, 1.0 - vv * (1.0 / (radius * radius)));
        sum += w * w * max(0.0, vn + origin.z * 0.0005) / (vv + peak * peak);
        tap = vec2(step_cs.x * tap.x - step_cs.y * tap.y, step_cs.y * tap.x + step_cs.x * tap.y);
    }
    float occlusion = sqrt(sum * (6.28318530718 * peak / samples));
    float visibility = clamp(1.0 - occlusion, 0.0, 1.0);
    fragColor = vec4(visibility * visibility, ao_pack(-origin.z * u.proj.w), 1.0);
}
