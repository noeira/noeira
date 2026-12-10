#version 450
// GLSL twin of gpu_shaders.mojo:SKYBOX_FRAGMENT_MSL. ⚠ NOT IN STEP for the classic
// path: no starfield here, and its gradient reads frag_uv.y as the vertex
// shader of this backend writes it. The physically based branch is the twin.

layout(location = 0) in vec2 frag_uv;

layout(location = 0) out vec4 fragColor;

layout(std140, set = 3, binding = 0) uniform SkyboxUniforms {
    vec4 top_color;     // Gradient top color (rgb + alpha)
    vec4 bottom_color;  // Gradient bottom color (rgb + alpha)
    vec4 mark_color;    // Starfield rgb, .w = density (not drawn on this backend)
    vec4 cam_right;     // Camera right basis, .w = tan(fovy/2)
    vec4 cam_up;        // Camera up basis,    .w = aspect
    vec4 cam_fwd;       // Camera forward basis, .w = physically based mode:
                        // sky intensity x display gain (0 = classic)
} sky;

// ── display transform of the physically based mode: see gpu_shaders.mojo:_PBR_DISPLAY_MSL ──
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

void main() {
    // The physically based mode — see the MSL twin.
    if (sky.cam_fwd.w != 0.0) {
        vec2 pndc = vec2(frag_uv.x, frag_uv.y) * 2.0 - 1.0;
        vec3 pdir = normalize(
            sky.cam_fwd.xyz
            + sky.cam_right.xyz * (pndc.x * sky.cam_right.w * sky.cam_up.w)
            + sky.cam_up.xyz * (pndc.y * sky.cam_right.w)
        );
        float e = asin(clamp(pdir.z, -1.0, 1.0)) / 1.5707963;
        float a = clamp(0.5 * (1.0 + 1.41421356 * e / sqrt(1.0 + e * e)), 0.0, 1.0);
        vec3 texel = mix(sky.bottom_color.rgb, sky.top_color.rgb, a);
        // The haze above the horizon disk's rim — see the MSL twin.
        if (sky.top_color.w > 0.0 && sky.cam_fwd.w > 0.0 && pdir.z < 0.0) {
            float k = min(-pdir.z / max(length(pdir.xy), 1e-9) * sky.top_color.w, 1.0);
            float hr = sky.bottom_color.w;
            texel = mix(texel, sky.mark_color.rgb, sky.mark_color.a * k * (1.0 + hr) / (1.0 + k * hr));
        }
        fragColor = vec4(pbr_display(texel, sky.cam_fwd.w), 1.0);
        return;
    }

    // Vertical gradient: uv.y=1 is top, uv.y=0 is bottom
    float t = frag_uv.y;
    vec3 color = mix(sky.bottom_color.rgb, sky.top_color.rgb, t);
    fragColor = vec4(color, 1.0);
}
