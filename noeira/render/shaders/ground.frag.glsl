#version 450
// GLSL twin of gpu_shaders.mojo:GROUND_FRAGMENT_MSL — keep the two in step.
// (The texture mode was missing here for a year while the MSL had it.)

layout(location = 0) in vec3 world_pos;
layout(location = 1) in vec3 world_normal;
layout(location = 2) in vec2 frag_uv;
layout(location = 3) in vec4 obj_material;
layout(location = 4) in vec4 horizon;   // xy from the disk's centre, z its radius (0 = none), w the haze ratio
layout(location = 5) in vec4 haze;      // rgb the haze's radiance, a its opacity
layout(location = 6) in float cut;      // >0: the disk's far part, nothing nearer than this

layout(location = 0) out vec4 fragColor;

layout(std140, set = 3, binding = 0) uniform SceneUniforms {
    mat4 view_proj;
    vec4 camera_pos;          // xyz eye; w = number of model lights (0..4)
    vec4 light_pos[4];        // xyz world; w = 1 spot, 0 directional
    vec4 light_dir[4];        // xyz unit; w = cos(cutoff), -2 = no cone
    vec4 light_diffuse[4];    // rgb; w = 1 the shadow map's light, 2 casts without a map, 0 does not cast
    vec4 light_specular[4];   // rgb; w = spot exponent
    vec4 light_ambient[4];    // rgb
    vec4 light_atten[4];      // constant, linear, quadratic
    vec4 headlight_ambient;   // rgb; w = active
    vec4 headlight_diffuse;   // rgb; w = global ambient
    vec4 headlight_specular;  // rgb
    vec4 camera_fwd;          // xyz unit view direction
    vec4 ground_params;
    vec4 fog_params;
} scene;

// Up to four shadow maps in one texture — see the MSL twin.
layout(std140, set = 3, binding = 1) uniform ShadowUniforms {
    mat4 light_view_proj[4];
    vec4 tile[4];  // xy the map's corner in the texture (uv), z its side, w its depth bias
    vec4 params;   // x=shadow_intensity, y=number of maps, z=the texture's size
} shadow;

layout(set = 2, binding = 0) uniform sampler2DShadow shadow_map;

float compute_shadow_one(vec3 wp, int k) {
    vec4 light_pos = shadow.light_view_proj[k] * vec4(wp, 1.0);
    vec3 proj = light_pos.xyz / light_pos.w;

    // Map NDC [-1,1] XY to UV [0,1]
    vec2 shadow_uv = proj.xy * 0.5 + 0.5;

    // Check if outside shadow map bounds
    if (shadow_uv.x < 0.0 || shadow_uv.x > 1.0 || shadow_uv.y < 0.0 || shadow_uv.y > 1.0 || proj.z < 0.0 || proj.z > 1.0) {
        return 1.0;  // Lit (outside shadow frustum)
    }

    float bias = shadow.tile[k].w;
    float current_depth = proj.z - bias;
    shadow_uv = shadow.tile[k].xy + shadow_uv * shadow.tile[k].z;

    // 3x3 PCF for soft shadows. The real map size, from
    // `<visual quality shadowsize=>`; zero means "not set".
    float shadow_val = 0.0;
    float smap = shadow.params.z > 0.5 ? shadow.params.z : 4096.0;
    float texel_size = 1.0 / smap;
    for (int x = -1; x <= 1; x++) {
        for (int y = -1; y <= 1; y++) {
            vec2 offset = vec2(float(x), float(y)) * texel_size;
            shadow_val += texture(shadow_map, vec3(shadow_uv + offset, current_depth));
        }
    }
    shadow_val /= 9.0;

    // Mix between full shadow and lit based on intensity
    float intensity = shadow.params.x;
    return 1.0 - intensity * (1.0 - shadow_val);
}

// The four maps' answers for a fragment — see the MSL twin.
vec4 compute_shadow(vec3 wp) {
    vec4 maps = vec4(1.0);
    int n = int(shadow.params.y + 0.5);
    if (n > 0) { maps.x = compute_shadow_one(wp, 0); }
    if (n > 1) { maps.y = compute_shadow_one(wp, 1); }
    if (n > 2) { maps.z = compute_shadow_one(wp, 2); }
    if (n > 3) { maps.w = compute_shadow_one(wp, 3); }
    return maps;
}

layout(set = 2, binding = 1) uniform sampler2D ground_texture;
// The environment cube of the physically based mode (a 1x1 black cube when none).
layout(set = 2, binding = 2) uniform samplerCube env_map;

vec3 mj_light_term(int li, vec3 N, vec3 V, vec3 P, vec3 base_rgb, vec3 mat_spec,
                   float spec_exp) {
    vec4 lpos = scene.light_pos[li];
    vec4 ldir = scene.light_dir[li];
    vec3 L;
    float att = 1.0;
    float spot = 1.0;
    if (lpos.w > 0.5) {
        vec3 d = lpos.xyz - P;
        float dist = length(d);
        L = d / max(dist, 1e-6);
        vec4 a = scene.light_atten[li];
        att = 1.0 / max(a.x + a.y * dist + a.z * dist * dist, 1e-6);
        if (ldir.w > -1.5) {
            float sd = dot(-L, ldir.xyz);
            spot = sd < ldir.w ? 0.0 : pow(max(sd, 1e-6), scene.light_specular[li].w);
        }
    } else {
        L = normalize(-ldir.xyz);
    }
    float ndl = max(dot(N, L), 0.0);
    vec3 H = normalize(L + V);
    float spec = ndl > 0.0 ? pow(max(dot(N, H), 1e-6), spec_exp) : 0.0;
    return att * spot * (scene.light_ambient[li].rgb * base_rgb
                         + ndl * scene.light_diffuse[li].rgb * base_rgb
                         + spec * scene.light_specular[li].rgb * mat_spec);
}

// What a light's shadow map says of a fragment — see the MSL twin (`mj_shadow_of`).
float mj_shadow_of(float code, vec4 maps) {
    if (code < 0.5 || (code > 1.5 && code < 2.5)) {
        return 1.0;
    }
    if (code < 1.5) {
        return maps.x;
    }
    return code < 3.5 ? maps.y : (code < 4.5 ? maps.z : maps.w);
}

vec3 mj_shade(vec3 N, vec3 V, vec3 P, vec3 base_rgb, float mat_specular,
              float mat_shininess, float mat_emission, vec4 shadow_factor) {
    float spec_exp = mat_shininess * 128.0;
    vec3 mat_spec = vec3(mat_specular);
    vec3 color = base_rgb * (mat_emission + scene.headlight_diffuse.w);
    if (scene.headlight_ambient.w > 0.5) {
        vec3 L = normalize(-scene.camera_fwd.xyz);
        float ndl = max(dot(N, L), 0.0);
        vec3 H = normalize(L + V);
        float spec = ndl > 0.0 ? pow(max(dot(N, H), 1e-6), spec_exp) : 0.0;
        color += scene.headlight_ambient.rgb * base_rgb
               + ndl * scene.headlight_diffuse.rgb * base_rgb
               + spec * scene.headlight_specular.rgb * mat_spec;
    }
    // A casting light is a pass of its own, clamped alone — see the MSL twin.
    // light_diffuse.w: 1 = the light the map was drawn from, 2 = casts, no map.
    vec3 cast_sum = vec3(0.0);
    int n = clamp(int(scene.camera_pos.w), 0, 4);
    for (int li = 0; li < n; li++) {
        vec3 term = mj_light_term(li, N, V, P, base_rgb, mat_spec, spec_exp);
        float w = scene.light_diffuse[li].w;
        if (w > 0.5) {
            cast_sum += mj_shadow_of(w, shadow_factor) * clamp(term, 0.0, 1.0);
        } else {
            color += term;
        }
    }
    return clamp(color, 0.0, 1.0) + cast_sum;
}

// GL_TEXTURE_CUBE_MAP face selection on an object-space position, then the
// face (s, t) as a 2D lookup — see the MSL twin.
vec2 mj_cube_uv(vec3 p) {
    vec3 a = abs(p);
    float ma;
    float sc;
    float tc;
    if (a.x >= a.y && a.x >= a.z) {
        ma = a.x;
        sc = p.x > 0.0 ? -p.z : p.z;
        tc = -p.y;
    } else if (a.y >= a.z) {
        ma = a.y;
        sc = p.x;
        tc = p.y > 0.0 ? p.z : -p.z;
    } else {
        ma = a.z;
        sc = p.z > 0.0 ? p.x : -p.x;
        tc = -p.y;
    }
    ma = max(ma, 1e-6);
    return vec2(0.5 * (sc / ma + 1.0), 0.5 * (tc / ma + 1.0));
}

// ── the physically based mode — GLSL twin of gpu_shaders.mojo:_PBR_MSL; keep the two in step ──
// Selected by scene.headlight_specular.w > 0 (the display gain); see the MSL twin
// for the slots it reads and for where each choice comes from.
vec3 pbr_srgb_to_linear(vec3 c) {
    vec3 lo = c / 12.92;
    vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
    return vec3(c.r <= 0.04045 ? lo.r : hi.r,
                c.g <= 0.04045 ? lo.g : hi.g,
                c.b <= 0.04045 ? lo.b : hi.b);
}

vec3 pbr_linear_to_srgb(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    return vec3(c.r <= 0.0031308 ? lo.r : hi.r,
                c.g <= 0.0031308 ? lo.g : hi.g,
                c.b <= 0.0031308 ? lo.b : hi.b);
}

vec3 pbr_neutral(vec3 c) {
    float start = 0.8 - 0.04;
    float x = min(c.r, min(c.g, c.b));
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    c -= offset;
    float peak = max(c.r, max(c.g, c.b));
    if (peak < start) {
        return c;
    }
    float d = 1.0 - start;
    float new_peak = 1.0 - d * d / (peak + d - start);
    c *= new_peak / peak;
    float g = 1.0 - 1.0 / (0.15 * (peak - new_peak) + 1.0);
    return mix(c, vec3(new_peak), g);
}

// ⚠ THE TONE MAP RUNS IN REC. 2020, as Filament's colour grading does: linear
// sRGB to Rec. 2020, PBR Neutral, back. In sRGB a saturated colour comes out
// paler (measured on an orange under 120,000 lux: Filament 255 100 8, this
// formula in sRGB 245 103 59, in Rec. 2020 255 100 2).
vec3 pbr_display(vec3 radiance, float gain) {
    if (gain < 0.0) {
        // A mirror's own picture: exposed, linear, clamped — see the MSL twin.
        return clamp(radiance * -gain, 0.0, 1.0);
    }
    vec3 c = radiance * gain;
    vec3 wide = vec3(0.6274 * c.r + 0.3293 * c.g + 0.0433 * c.b,
                       0.0691 * c.r + 0.9195 * c.g + 0.0114 * c.b,
                       0.0164 * c.r + 0.0880 * c.g + 0.8956 * c.b);
    wide = pbr_neutral(wide);
    vec3 back = vec3(1.6605 * wide.r - 0.5876 * wide.g - 0.0728 * wide.b,
                       -0.1246 * wide.r + 1.1329 * wide.g - 0.0083 * wide.b,
                       -0.0182 * wide.r - 0.1006 * wide.g + 1.1187 * wide.b);
    return pbr_linear_to_srgb(back);
}

// The specular lobe's directional albedo with F = 1 (the y of Filament's DFG
// table), 8 x 8: rows perceptual roughness 0..1, columns NoV 0..1. Computed by
// importance sampling GGX with the visibility term above, by
// tools/render/pbr_spec_albedo_table.py. Bilinear lookup.
const float pbr_e_table[64] = float[64](
    0.9148, 0.9999, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
    0.9824, 0.9874, 0.9969, 0.9988, 0.9993, 0.9997, 0.9999, 0.9998,
    0.9897, 0.9007, 0.9525, 0.9736, 0.9837, 0.9881, 0.9908, 0.9925,
    0.9909, 0.8720, 0.8673, 0.8951, 0.9194, 0.9366, 0.9484, 0.9566,
    0.9910, 0.8565, 0.8108, 0.8015, 0.8092, 0.8241, 0.8401, 0.8549,
    0.9906, 0.8233, 0.7471, 0.7055, 0.6837, 0.6749, 0.6739, 0.6779,
    0.9898, 0.7688, 0.6641, 0.5974, 0.5513, 0.5181, 0.4938, 0.4759,
    0.9888, 0.7031, 0.5704, 0.4840, 0.4220, 0.3747, 0.3373, 0.3070
);

float pbr_spec_albedo(float NoV, float perceptual) {
    float x = clamp(NoV, 0.0, 1.0) * 7.0;
    float y = clamp(perceptual, 0.0, 1.0) * 7.0;
    int x0 = min(int(x), 6);
    int y0 = min(int(y), 6);
    float fx = x - float(x0);
    float fy = y - float(y0);
    float a = mix(pbr_e_table[y0 * 8 + x0], pbr_e_table[y0 * 8 + x0 + 1], fx);
    float b = mix(pbr_e_table[(y0 + 1) * 8 + x0], pbr_e_table[(y0 + 1) * 8 + x0 + 1], fx);
    return mix(a, b, fy);
}

// The same integral weighted by Schlick's (1 - VoH)^5 (the x of Filament's DFG
// table): what the lobe reflects of an environment at f0 = 0. Same layout, same
// tool. The environment's specular reflectance is mix(fc, e, f0).
const float pbr_fc_table[64] = float[64](
    0.8800, 0.4623, 0.1859, 0.0609, 0.0145, 0.0019, 0.0001, 0.0000,
    0.7338, 0.4414, 0.1835, 0.0612, 0.0148, 0.0020, 0.0001, 0.0000,
    0.4433, 0.2974, 0.1530, 0.0587, 0.0165, 0.0030, 0.0002, 0.0000,
    0.2526, 0.1642, 0.0940, 0.0438, 0.0157, 0.0039, 0.0006, 0.0000,
    0.1465, 0.0893, 0.0511, 0.0260, 0.0111, 0.0036, 0.0007, 0.0000,
    0.0908, 0.0503, 0.0277, 0.0143, 0.0065, 0.0025, 0.0006, 0.0000,
    0.0617, 0.0300, 0.0156, 0.0078, 0.0036, 0.0015, 0.0004, 0.0000,
    0.0461, 0.0189, 0.0091, 0.0044, 0.0020, 0.0008, 0.0003, 0.0000
);

float pbr_spec_fresnel(float NoV, float perceptual) {
    float x = clamp(NoV, 0.0, 1.0) * 7.0;
    float y = clamp(perceptual, 0.0, 1.0) * 7.0;
    int x0 = min(int(x), 6);
    int y0 = min(int(y), 6);
    float fx = x - float(x0);
    float fy = y - float(y0);
    float a = mix(pbr_fc_table[y0 * 8 + x0], pbr_fc_table[y0 * 8 + x0 + 1], fx);
    float b = mix(pbr_fc_table[(y0 + 1) * 8 + x0], pbr_fc_table[(y0 + 1) * 8 + x0 + 1], fx);
    return mix(a, b, fy);
}

// A world direction (+z up) as a lookup into the environment cube (+y up):
// MuJoCo turns an image light a quarter turn about x.
vec3 pbr_cube_dir(vec3 d) {
    return vec3(d.x, d.z, -d.y);
}

// A tangent-space normal map applied without vertex tangents: the frame comes
// from the screen-space derivatives of the position and of the UVs.
// ⚠ GREEN IS NEGATED: `uv.y` runs DOWN the image here (glTF's convention, which
// the OBJ loader's flip of `vt` keeps), and a normal map's green points up it.
// ⚠ NOT MuJoCo's FRAME. Its Filament path builds the tangent from the normal
// alone, so there a map's bumps face an arbitrary way; here they face the way
// the map's author meant.
vec3 pbr_perturb_normal(vec3 N, vec3 P, vec2 uv, vec3 texel) {
    vec3 dp1 = dFdx(P);
    vec3 dp2 = dFdy(P);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-20));
    vec3 n = texel * 2.0 - 1.0;
    // ⚠ BOTH SIGNS ARE THE FRAMEBUFFER'S: Metal and Vulkan count screen y
    // downwards, which turns the derivative frame over (T and B both). With
    // green's own negation above, that leaves -T and +B. Checked on a dome lit
    // from +x and from +y: the lit side faces the light.
    return normalize(-T * (invmax * n.x) + B * (invmax * n.y) + N * n.z);
}

vec3 pbr_brdf(vec3 N, vec3 V, vec3 L, vec3 diffuse, vec3 f0, float alpha, vec3 energy) {
    vec3 H = normalize(V + L);
    float NoV = max(dot(N, V), 1e-4);
    float NoL = clamp(dot(N, L), 0.0, 1.0);
    float NoH = clamp(dot(N, H), 0.0, 1.0);
    float LoH = clamp(dot(L, H), 0.0, 1.0);
    float a2 = alpha * alpha;
    float dd = (NoH * a2 - NoH) * NoH + 1.0;
    float D = a2 / (3.14159265 * dd * dd);
    float vis = 0.5 / max(NoL * sqrt(NoV * NoV * (1.0 - a2) + a2)
                          + NoV * sqrt(NoL * NoL * (1.0 - a2) + a2), 1e-5);
    vec3 F = f0 + (1.0 - f0) * pow(1.0 - LoH, 5.0);
    return (diffuse / 3.14159265 + D * vis * F * energy) * NoL;
}

// Filament's multi-bounce occlusion — see the MSL twin (`pbr_multi_bounce`).
vec3 pbr_multi_bounce(float visibility, vec3 albedo) {
    vec3 a = 2.0404 * albedo - 0.3324;
    vec3 b = -4.7951 * albedo + 0.6417;
    vec3 c = 2.7552 * albedo + 0.6903;
    return max(vec3(visibility), ((visibility * a + b) * visibility + c) * visibility);
}

vec3 pbr_shade(vec3 N, vec3 V, vec3 P, vec3 base_lin, float mat_x, float mat_y,
               vec3 orm, vec4 shadow_factor, float ssao) {
    vec3 diffuse;
    vec3 f0;
    float perceptual;
    if (mat_x < 0.0 || mat_y < 0.0) {
        // `orm`: a map's occlusion, roughness and metallic (1 1 1 without one);
        // the last two MULTIPLY the material's factors, as glTF defines them.
        float roughness = (mat_x < 0.0 ? -mat_x - 1.0 : 1.0) * orm.g;
        float metallic = (mat_y < 0.0 ? -mat_y - 1.0 : 1.0) * orm.b;
        diffuse = base_lin * (1.0 - metallic);
        f0 = vec3(0.04 * (1.0 - metallic)) + base_lin * metallic;
        perceptual = roughness;
    } else {
        float spec = 0.2 * mat_y;
        diffuse = base_lin * (1.0 - spec);
        f0 = vec3(spec);
        perceptual = 1.0 - 0.1 * mat_x;
    }
    perceptual = clamp(perceptual, 0.045, 1.0);
    float alpha = perceptual * perceptual;
    // Filament's compensation for the energy a single-scattering lobe loses:
    // 1 + f0 (1 / E - 1). It is what keeps a rough metal from going dark.
    vec3 energy = vec3(1.0) + f0 * (1.0 / pbr_spec_albedo(max(dot(N, V), 1e-4), perceptual) - 1.0);

    vec3 color = vec3(0.0);
    int n = clamp(int(scene.camera_pos.w), 0, 4);
    for (int li = 0; li < n; li++) {
        vec4 lpos = scene.light_pos[li];
        vec4 ldir = scene.light_dir[li];
        vec3 L;
        float att = 1.0;
        if (lpos.w > 0.5) {
            vec3 d = lpos.xyz - P;
            float d2 = max(dot(d, d), 1e-4);
            L = d * inversesqrt(d2);
            float light_range = max(scene.light_atten[li].w, 1e-3);
            float f = d2 / (light_range * light_range);
            float window = clamp(1.0 - f * f, 0.0, 1.0);
            att = window * window / d2;
            if (ldir.w > -1.5) {
                float cos_outer = ldir.w;
                float cos_inner = cos(0.8 * acos(clamp(cos_outer, -1.0, 1.0)));
                float cone = clamp((dot(-L, ldir.xyz) - cos_outer)
                                   / max(cos_inner - cos_outer, 1.0 / 1024.0), 0.0, 1.0);
                att *= cone * cone;
            }
        } else {
            L = normalize(-ldir.xyz);
        }
        float w = scene.light_diffuse[li].w;
        float lit = mj_shadow_of(w, shadow_factor);
        color += lit * att * scene.light_ambient[li].w * scene.light_diffuse[li].rgb
                 * pbr_brdf(N, V, L, diffuse, f0, alpha, energy);
    }
    // The headlight, as MuJoCo's viewer adds it — see the MSL twin.
    if (scene.headlight_diffuse.w > 0.0) {
        color += scene.headlight_diffuse.w * scene.headlight_diffuse.rgb
                 * pbr_brdf(N, V, normalize(-scene.camera_fwd.xyz), diffuse, f0, alpha, energy);
    }

    // The environment: an image light's cube, `scene.camera_fwd.w` its intensity
    // (0 = none) and `scene.fog_params.w` its last mip level. As Filament lights
    // with a cube that is not prefiltered: the diffuse term reads the LAST mip
    // around the normal, the specular term a mip chosen by roughness along the
    // reflected ray, weighted by mix(fc, e, f0).
    float env_intensity = scene.camera_fwd.w;
    if (env_intensity > 0.0) {
        float NoV = max(dot(N, V), 1e-4);
        float e_y = pbr_spec_albedo(NoV, perceptual);
        vec3 dfg = vec3(pbr_spec_fresnel(NoV, perceptual));
        dfg = dfg + f0 * (e_y - dfg);
        float max_lod = scene.fog_params.w;
        vec3 R = mix(reflect(-V, N), N, alpha * alpha);
        vec3 spec_env;
        vec3 diff_env;
        if (max_lod < 0.0) {
            // MuJoCo's bundled environment, kept as its irradiance — see the MSL twin.
            diff_env = textureLod(env_map, pbr_cube_dir(N), 0.0).rgb;
            spec_env = textureLod(env_map, pbr_cube_dir(R), 0.0).rgb;
        } else {
            float lod = max_lod * perceptual * (2.0 - perceptual);
            spec_env = textureLod(env_map, pbr_cube_dir(R), lod).rgb;
            // Filament's `diffuseIrradiance` without spherical harmonics: four
            // taps of the last mip, one of ITS texels (a whole face) to each side
            // of the normal. Measured on a matte sphere under a red-above,
            // blue-below cube: Filament 209 114 172 near the top, one tap 225 114
            // 150, four taps 209 114 174.
            vec3 t0 = cross(N, vec3(0.0, 1.0, 0.0));
            if (dot(t0, t0) < 1e-6) {
                t0 = cross(N, vec3(1.0, 0.0, 0.0));
            }
            t0 = normalize(t0);
            vec3 t1 = cross(t0, N);
            diff_env = 0.25 * (textureLod(env_map, pbr_cube_dir(N - t0 - t1), max_lod).rgb
                                    + textureLod(env_map, pbr_cube_dir(N + t0 - t1), max_lod).rgb
                                    + textureLod(env_map, pbr_cube_dir(N + t0 + t1), max_lod).rgb
                                    + textureLod(env_map, pbr_cube_dir(N - t0 + t1), max_lod).rgb);
            // A map's occlusion dims the environment only (never a direct light):
            // the diffuse term by the value, the specular term by Lagarde's fit.
        }
        float ao = min(orm.r, ssao);
        float spec_ao = clamp(pow(NoV + ao, exp2(-16.0 * alpha - 1.0)) - 1.0 + ao, 0.0, 1.0);
        color += env_intensity * (pbr_multi_bounce(ao, diffuse) * diffuse * diff_env * (vec3(1.0) - dfg)
                                  + pbr_multi_bounce(spec_ao, f0) * dfg * spec_env * energy);
    }
    return color;
}

layout(set = 2, binding = 4) uniform sampler2D ao_tex;

// The screen-space ambient occlusion at a fragment — see the MSL twin (`pbr_ssao`).
float pbr_ssao(vec3 P) {
    vec4 clip = scene.view_proj * vec4(P, 1.0);
    vec2 size = vec2(textureSize(ao_tex, 0));
    vec2 st = vec2(0.5 + 0.5 * clip.x / clip.w, 0.5 + 0.5 * clip.y / clip.w) * size - 0.5;
    vec2 f = fract(st);
    ivec2 ij = ivec2(floor(st));
    int w1 = int(size.x) - 1;
    int h1 = int(size.y) - 1;
    int x0 = clamp(ij.x, 0, w1);
    int x1 = clamp(ij.x + 1, 0, w1);
    int y0 = clamp(h1 - ij.y, 0, h1);
    int y1 = clamp(h1 - ij.y - 1, 0, h1);
    vec3 s00 = texelFetch(ao_tex, ivec2(x0, y0), 0).rgb;
    vec3 s10 = texelFetch(ao_tex, ivec2(x1, y0), 0).rgb;
    vec3 s01 = texelFetch(ao_tex, ivec2(x0, y1), 0).rgb;
    vec3 s11 = texelFetch(ao_tex, ivec2(x1, y1), 0).rgb;
    vec4 ao = vec4(s01.r, s11.r, s10.r, s00.r);
    vec4 depths = vec4(s01.g * (256.0 / 257.0) + s01.b * (1.0 / 257.0),
                       s11.g * (256.0 / 257.0) + s11.b * (1.0 / 257.0),
                       s10.g * (256.0 / 257.0) + s10.b * (1.0 / 257.0),
                       s00.g * (256.0 / 257.0) + s00.b * (1.0 / 257.0)) * -scene.ground_params.w;
    vec4 b = vec4((1.0 - f.x) * f.y, f.x * f.y, f.x * (1.0 - f.y), (1.0 - f.x) * (1.0 - f.y));
    vec4 w = (vec4(-clip.w) - depths) * 20.0;
    w = max(vec4(0.00006103515625), 1.0 - w * w) * b;
    return dot(ao, w / (w.x + w.y + w.z + w.w));
}

layout(set = 2, binding = 3) uniform sampler2D mirror_tex;

// A planar mirror — see the MSL twin (`pbr_mirror`).
vec3 pbr_mirror(vec3 P, vec3 N, vec3 V, float reflectance, vec3 base_lin, float roughness,
                float metallic) {
    vec4 clip = scene.view_proj * vec4(P, 1.0);
    vec2 uv = vec2(0.5 - 0.5 * clip.x / clip.w, 0.5 - 0.5 * clip.y / clip.w);
    vec3 sum = texture(mirror_tex, uv).rgb;
    if (roughness > 0.0) {
        vec2 texel = 1.0 / vec2(textureSize(mirror_tex, 0));
        float radius = roughness * 32.0;
        const vec2 taps[8] = vec2[8](
            vec2( 1.0,  0.0), vec2(-1.0,  0.0), vec2( 0.0,  1.0), vec2( 0.0, -1.0),
            vec2( 0.7,  0.7), vec2(-0.7,  0.7), vec2( 0.7, -0.7), vec2(-0.7, -0.7));
        for (int i = 0; i < 8; i++) {
            sum += texture(mirror_tex, uv + taps[i] * radius * texel).rgb;
            sum += texture(mirror_tex, uv + taps[i] * radius * 0.5 * texel).rgb;
        }
        sum /= 17.0;
    }
    vec3 f0 = mix(vec3(reflectance), base_lin, metallic);
    vec3 fresnel = f0 + (vec3(1.0) - f0) * pow(1.0 - max(dot(N, V), 1e-4), 5.0);
    return sum * fresnel * (2.0 / scene.headlight_specular.w);
}

void main() {
    // Ground color — three modes based on ground_params encoding:
    //   ground_params.z > 1.5: texture mode, xy = texture repeats PER METRE
    //   ground_params.x < 0: solid color mode, color = abs(ground_params.xyz)
    //   else: checker mode, light tile = ground_params.xyz
    vec3 base_color;

    if (scene.ground_params.z > 1.5) {
        // MuJoCo's mapping, from the vertex stage — see the MSL twin.
        base_color = texture(ground_texture, frag_uv).rgb;
    } else if (scene.ground_params.x < -0.001) {
        base_color = -scene.ground_params.xyz;
    } else {
        vec3 checker_color1 = vec3(0.35, 0.35, 0.38);
        vec3 checker_color2 = vec3(0.22, 0.22, 0.25);
        if (scene.ground_params.x > 0.001 || scene.ground_params.y > 0.001 || scene.ground_params.z > 0.001) {
            checker_color1 = scene.ground_params.xyz;
            checker_color2 = vec3(0.0, 0.0, 0.0);
        }
        float tile_size = 1.0;
        vec2 tile = floor(world_pos.xy / tile_size);
        float checker = abs(mod(tile.x + tile.y, 2.0));
        base_color = mix(checker_color1, checker_color2, checker);
    }

    vec4 shadow_factor = compute_shadow(world_pos);
    vec3 N = vec3(0.0, 0.0, 1.0);
    vec3 V = normalize(scene.camera_pos.xyz - world_pos);

    // The physically based mode — see the MSL twin.
    if (scene.headlight_specular.w != 0.0) {
        vec3 base_lin = scene.ground_params.z > 1.5 ? base_color : pbr_srgb_to_linear(base_color);
        float ssao = scene.fog_params.z > 1.5 ? pbr_ssao(world_pos) : 1.0;
        vec3 radiance = pbr_shade(N, V, world_pos, base_lin, obj_material.x, obj_material.y,
                                  vec3(1.0), shadow_factor, ssao);
        // The plane as a mirror — see the MSL twin.
        if (obj_material.z < 0.0 && mod(scene.fog_params.z, 2.0) > 0.5) {
            float mx = obj_material.x;
            float my = obj_material.y;
            bool mr = mx < 0.0 || my < 0.0;
            radiance += pbr_mirror(world_pos, N, V, -obj_material.z - 1.0, base_lin,
                                   mr ? (mx < 0.0 ? -mx - 1.0 : 1.0) : 0.0,
                                   mr ? (my < 0.0 ? -my - 1.0 : 1.0) : 0.0);
        }
        // No fade into the sky here — see the MSL twin.
        // The horizon disk and the lower half of the haze — see the MSL twin.
        if (horizon.z > 0.0) {
            float rho = length(horizon.xy);
            float rim = horizon.z;
            float ratio = horizon.w;
            if (rho > rim || max(abs(horizon.x), abs(horizon.y)) < cut) {
                discard;
            }
            if (scene.headlight_specular.w > 0.0 && ratio > 0.0) {
                float t = clamp((rho - (1.0 - ratio) * rim)
                                / (rim * ratio * ratio / (1.0 + ratio) + rho * ratio / (1.0 + ratio)),
                                0.0, 1.0);
                radiance = mix(radiance, haze.rgb, t * haze.a);
            }
        }
        fragColor = vec4(pbr_display(radiance, scene.headlight_specular.w), 1.0);
        return;
    }

    vec3 lit = mj_shade(N, V, world_pos, vec3(1.0), obj_material.y,
                        obj_material.x, obj_material.w, shadow_factor);
    base_color = lit * base_color;

    // Linear fog
    float fog_start = scene.fog_params.x;
    float fog_end = scene.fog_params.y;
    if (fog_end > fog_start) {
        float fog_dist = length(world_pos - scene.camera_pos.xyz);
        float fog_factor = clamp((fog_dist - fog_start) / (fog_end - fog_start), 0.0, 1.0);
        vec3 fog_color = vec3(0.5, 0.495, 0.48);
        base_color = mix(base_color, fog_color, fog_factor);
    }

    // Distance fade
    float dist = length(world_pos.xy - scene.camera_pos.xy);
    float edge_fade = 1.0 - smoothstep(8.0, 12.0, dist);

    // ⚠ THE GROUND IS OPAQUE — see the MSL twin in gpu_shaders.mojo.
    fragColor = vec4(base_color, edge_fade);
}
