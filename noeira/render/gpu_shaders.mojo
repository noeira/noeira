"""MSL Shader Source Strings for GPU 3D Renderer.

Seven shader pairs as comptime string constants:
  1. Solid object shaders (MuJoCo's fixed-function light model + shadow sampling + per-object material)
  2. Ground shaders (procedural checkerboard + shadow sampling + material)
  3. Line shaders (flat color, no lighting)
  4. Shadow map shaders (depth-only pass from light POV)
  5. Reflection shaders (Z-flipped, darkened, semi-transparent)
  6. Skybox shaders (fullscreen vertical gradient)

SDL_GPU MSL binding convention:
  - [[buffer(0)]] = uniform slot 0
  - [[buffer(1)]] = uniform slot 1
  - Vertex buffers auto-bound at [[buffer(14+)]] by SDL_GPU
  - [[stage_in]] for vertex attributes from pipeline layout
  - [[texture(0)]], [[sampler(0)]] = fragment sampler slot 0
"""


# --- Shared SceneUniforms MSL struct definition (used in multiple shaders) ---
# 560B — `gpu_types.SCENE_UNIFORMS_BYTES`. ⚠ THREE HAND-WRITTEN COPIES OF
# THIS STRUCT EXIST: here, `gpu_types.SceneUniforms`, and every
# `shaders/*.glsl`. Move them together.

comptime _SCENE_UNIFORMS_MSL = """
struct SceneUniforms {
    float4x4 view_proj;
    float4 camera_pos;          // xyz eye; w = number of model lights (0..4)
    float4 light_pos[4];        // xyz world; w = 1 spot, 0 directional
    float4 light_dir[4];        // xyz unit; w = cos(cutoff), -2 = no cone
    float4 light_diffuse[4];    // rgb; w = 1 the shadow map's light, 2 casts without a map, 0 does not cast
    float4 light_specular[4];   // rgb; w = spot exponent
    float4 light_ambient[4];    // rgb
    float4 light_atten[4];      // constant, linear, quadratic
    float4 headlight_ambient;   // rgb; w = active
    float4 headlight_diffuse;   // rgb; w = global ambient
    float4 headlight_specular;  // rgb
    float4 camera_fwd;          // xyz unit view direction
    float4 ground_params;       // see draw_ground_grid
    float4 fog_params;          // x = fogstart, y = fogend, z = ground reflectance
};
"""

# --- MuJoCo's light model, shared by the solid, ground and reflection passes ---
#
# ⚠ A TRANSCRIPTION, NOT A DESIGN. `render_gl3.c:initLights` / `adjustLight`
# program OpenGL's fixed-function lighting and this is that equation
# (GL 2.1 spec 2.14.1) with the values MuJoCo feeds it:
#
#   * material: ambient = diffuse = rgba (GL_COLOR_MATERIAL), specular =
#     (mat.specular,)*3, shininess = mat.shininess * 128, emission =
#     mat.emission * rgba  (`render_gl3.c:302-316`)
#   * per light: ambient/diffuse/specular RGB; a DIRECTIONAL light has no
#     position and no cone; a SPOT has position, cutoff, exponent and
#     constant/linear/quadratic attenuation  (`initLights`)
#   * the headlight is one more DIRECTIONAL light at the eye, aimed along the
#     view, with `<visual headlight>`'s colours  (`mjv_makeLights`)
#   * global ambient is 0.3 only when there is no light at all
#     (`initLights`, "create some ambient light if no supported lights")
#   * LOCAL_VIEWER = 1, so the half-vector uses the true eye direction
#   * the specular term is zero where N.L <= 0 (the spec's "f")
#
# Shadow, and the PASSES. `mjr_render` draws the scene once with the lights
# that do not cast ("regular rendering": emission, the headlight, every
# non-casting light), then once more PER CASTING LIGHT with that light alone,
# no emission, blended `GL_ONE, GL_ONE`, an occluded fragment discarded. Each
# pass is lit, clamped to 1 and textured by itself, so:
#
#   colour = clamp(regular) * texel + sum over casters of visible * clamp(caster) * texel
#
# and an occluded fragment loses ALL of the casting light, its ambient too.
# `mj_shade` returns the bracket before the texel; the caller multiplies and
# must not clamp again (the target does). Summing every light into one clamp,
# as this did, capped a sunlit textured floor at the texel's own colour while
# its shadow stayed near it: the shadow was there and could hardly be seen.
#
# ⚠ ONE MAP, drawn from the first light with `castshadow`
# (`Renderer3D._shadow_caster`): `light_diffuse.w` is 1 on that light, 2 on a
# casting light without a map (a pass of its own, never occluded), 0 on the
# others. MuJoCo draws a map per casting light. Its shadow edge is also hard
# (`glAlphaFunc(GL_GEQUAL, 0.99)` on the comparison); the 3x3 filter here is
# softer on purpose.
#
# The old shader was a Blinn-Phong of its own — every light directional,
# ambient summed as a scalar, shininess remapped 4..128 — and on a scene lit
# by two 45-degree spots it put both at full strength on the table (1.6 =
# flat white) and neither on the walls (black).

comptime _MJ_SHADE_MSL = """
static inline float3 mj_light_term(constant SceneUniforms &scene, int li,
                                   float3 N, float3 V, float3 P,
                                   float3 base_rgb, float3 mat_spec,
                                   float spec_exp) {
    float4 lpos = scene.light_pos[li];
    float4 ldir = scene.light_dir[li];
    float3 L;
    float att = 1.0;
    float spot = 1.0;
    if (lpos.w > 0.5) {
        float3 d = lpos.xyz - P;
        float dist = length(d);
        L = d / max(dist, 1e-6);
        float4 a = scene.light_atten[li];
        att = 1.0 / max(a.x + a.y * dist + a.z * dist * dist, 1e-6);
        if (ldir.w > -1.5) {
            float sd = dot(-L, ldir.xyz);
            spot = sd < ldir.w ? 0.0 : pow(max(sd, 1e-6), scene.light_specular[li].w);
        }
    } else {
        L = normalize(-ldir.xyz);
    }
    float ndl = max(dot(N, L), 0.0);
    float3 H = normalize(L + V);
    float spec = ndl > 0.0 ? pow(max(dot(N, H), 1e-6), spec_exp) : 0.0;
    return att * spot * (scene.light_ambient[li].rgb * base_rgb
                         + ndl * scene.light_diffuse[li].rgb * base_rgb
                         + spec * scene.light_specular[li].rgb * mat_spec);
}

// What a light's shadow map says of a fragment. `code` is the light's
// `light_diffuse.w`: 0 it casts no shadow, 1 it casts through the first map,
// 2 it casts and has no map (nothing occludes it), 3 4 5 through the second,
// third and fourth map. `maps` holds the four maps' answers (`compute_shadow`).
static inline float mj_shadow_of(float code, float4 maps) {
    if (code < 0.5 || (code > 1.5 && code < 2.5)) {
        return 1.0;
    }
    if (code < 1.5) {
        return maps.x;
    }
    return code < 3.5 ? maps.y : (code < 4.5 ? maps.z : maps.w);
}

static inline float3 mj_shade(constant SceneUniforms &scene,
                              float3 N, float3 V, float3 P, float3 base_rgb,
                              float mat_specular, float mat_shininess,
                              float mat_emission, float4 shadow_factor) {
    float spec_exp = mat_shininess * 128.0;
    float3 mat_spec = float3(mat_specular);
    float3 color = base_rgb * (mat_emission + scene.headlight_diffuse.w);
    if (scene.headlight_ambient.w > 0.5) {
        float3 L = normalize(-scene.camera_fwd.xyz);
        float ndl = max(dot(N, L), 0.0);
        float3 H = normalize(L + V);
        float spec = ndl > 0.0 ? pow(max(dot(N, H), 1e-6), spec_exp) : 0.0;
        color += scene.headlight_ambient.rgb * base_rgb
               + ndl * scene.headlight_diffuse.rgb * base_rgb
               + spec * scene.headlight_specular.rgb * mat_spec;
    }
    // A casting light is a pass of its own (see the header): clamped alone,
    // and scaled by what its map says of it (`mj_shadow_of`).
    float3 cast_sum = float3(0.0);
    int n = clamp(int(scene.camera_pos.w), 0, 4);
    for (int li = 0; li < n; li++) {
        float3 term = mj_light_term(scene, li, N, V, P, base_rgb, mat_spec, spec_exp);
        float w = scene.light_diffuse[li].w;
        if (w > 0.5) {
            cast_sum += mj_shadow_of(w, shadow_factor) * clamp(term, 0.0, 1.0);
        } else {
            color += term;
        }
    }
    return clamp(color, 0.0, 1.0) + cast_sum;
}

// GL_TEXTURE_CUBE_MAP's face selection (GL 2.1 spec table 3.19) on an
// object-space position, then the face's (s, t) as a 2D lookup — MuJoCo
// uploads a square `type="cube"` image to all six faces
// (`render_context.c`: "assign data: repeated"), so one 2D texture is the
// whole cube.
static inline float2 mj_cube_uv(float3 p) {
    float3 a = abs(p);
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
    return float2(0.5 * (sc / ma + 1.0), 0.5 * (tc / ma + 1.0));
}
"""

# The physically based mode, shared by the solid and ground fragment shaders.
# ⚠ IT HAS A GLSL TWIN in `shaders/solid.frag.glsl` and `shaders/ground.frag.glsl`.
#
# It is selected per frame by `scene.headlight_specular.w > 0`, which then holds
# the display gain; with 0 there every shader takes the classic path above and
# nothing here runs. No uniform grew for it: it reads slots the classic model
# leaves at zero.
#
#   scene.headlight_specular.w   the exposure (see `pbr_display`)
#   scene.light_ambient[i].w     the light's photometric intensity
#   scene.light_atten[i].w       its range (falloff radius), spot and point
#   obj_material.x, .y           NEGATIVE marks a metallic-roughness material:
#                                x = -(1 + roughness), y = -(1 + metallic).
#                                Non-negative is the classic pair (shininess,
#                                specular), shaded as specular-glossiness
#   obj_material.z               NEGATIVE marks a mirror (a plane or a box with
#                                `reflectance`): -(1 + reflectance), and 2 more
#                                when the draw has a texture. See `pbr_mirror`
#   scene.fog_params.z           what the main view has bound, as bits: 1 the
#                                mirrors' pictures, 2 the ambient occlusion.
#                                0 in a mirror's own pass and in an inset
#   scene.ground_params.w        the distance the ambient occlusion's depths are
#                                packed over (`pbr_ssao`)
#   scene.headlight_specular.w   NEGATIVE in a mirror's own pass: minus the
#                                exposure, and the output is linear
#
# The target is MuJoCo 4's Filament picture of the same scene, so the choices
# are MuJoCo's (`src/render/filament`), each measured or read there:
#   * Filament's standard model: GGX, height-correlated Smith visibility,
#     Schlick Fresnel with f90 = 1, Lambert diffuse; perceptual roughness
#     clamped at 0.045 and squared.
#   * a dielectric's f0 is 0.04 (Filament's default reflectance, never set);
#   * a classic material is specular-glossiness with specularColor = 0.2 *
#     specular and glossiness = 0.1 * shininess;
#   * `rgba` is LINEAR (MuJoCo 4.2; it was sRGB until then, so a plain colour
#     and a texel of the same value now look the same); a texture is linear
#     unless flagged sRGB (the sampler
#     then returns linear values, so nothing is converted here);
#   * a spot's cone falls off between (1 - 0.2) * cutoff and cutoff, squared;
#     its distance falloff is the inverse square windowed to zero at `range`;
#   * display = sRGB(PBR Neutral(radiance * exposure)); in the fallback mode
#     (no light of the model has an intensity) radiance * exposure as it is, no
#     tone map and no sRGB: `scene.headlight_ambient.w` = 1, and in the sky's
#     block a NEGATIVE `bottom_color.w`, -(1 + haze ratio). MuJoCo 4.2; until
#     then a factor 2 came with it, and the fallback mode was mapped too.
comptime _PBR_DISPLAY_MSL = """
static inline float3 pbr_linear_to_srgb(float3 c) {
    c = clamp(c, 0.0, 1.0);
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(c, float3(1.0 / 2.4)) - 0.055;
    return float3(c.r <= 0.0031308 ? lo.r : hi.r,
                  c.g <= 0.0031308 ? lo.g : hi.g,
                  c.b <= 0.0031308 ? lo.b : hi.b);
}

// Khronos PBR Neutral, the tone mapper of a scene with physical lights.
static inline float3 pbr_neutral(float3 c) {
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
    return mix(c, float3(new_peak), g);
}

// Linear scene radiance to what the framebuffer holds.
// ⚠ THE TONE MAP RUNS IN REC. 2020, as Filament's colour grading does: linear
// sRGB to Rec. 2020, PBR Neutral, back. In sRGB a saturated colour comes out
// paler (measured on an orange under 120,000 lux: Filament 255 100 8, this
// formula in sRGB 245 103 59, in Rec. 2020 255 100 2).
static inline float3 pbr_display(float3 radiance, float gain, bool linear_out) {
    if (gain < 0.0) {
        // A mirror's own picture (`Renderer3D._draw_mirror_passes`): exposed,
        // linear, no tone map, clamped by its 8-bit target. That is
        // what Filament's reflection view writes (post-processing off, RGBA8).
        return clamp(radiance * -gain, 0.0, 1.0);
    }
    float3 c = radiance * gain;
    if (linear_out) {
        return clamp(c, 0.0, 1.0);          // the fallback mode
    }
    float3 wide = float3(0.6274 * c.r + 0.3293 * c.g + 0.0433 * c.b,
                       0.0691 * c.r + 0.9195 * c.g + 0.0114 * c.b,
                       0.0164 * c.r + 0.0880 * c.g + 0.8956 * c.b);
    wide = pbr_neutral(wide);
    float3 back = float3(1.6605 * wide.r - 0.5876 * wide.g - 0.0728 * wide.b,
                       -0.1246 * wide.r + 1.1329 * wide.g - 0.0083 * wide.b,
                       -0.0182 * wide.r - 0.1006 * wide.g + 1.1187 * wide.b);
    return pbr_linear_to_srgb(back);
}

"""

comptime _PBR_MSL = _PBR_DISPLAY_MSL + """
// The specular lobe's directional albedo with F = 1 (the y of Filament's DFG
// table), 8 x 8: rows perceptual roughness 0..1, columns NoV 0..1. Computed by
// importance sampling GGX with the visibility term above, by
// tools/render/pbr_spec_albedo_table.py. Bilinear lookup.
constant float pbr_e_table[64] = {
    0.9148, 0.9999, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
    0.9824, 0.9874, 0.9969, 0.9988, 0.9993, 0.9997, 0.9999, 0.9998,
    0.9897, 0.9007, 0.9525, 0.9736, 0.9837, 0.9881, 0.9908, 0.9925,
    0.9909, 0.8720, 0.8673, 0.8951, 0.9194, 0.9366, 0.9484, 0.9566,
    0.9910, 0.8565, 0.8108, 0.8015, 0.8092, 0.8241, 0.8401, 0.8549,
    0.9906, 0.8233, 0.7471, 0.7055, 0.6837, 0.6749, 0.6739, 0.6779,
    0.9898, 0.7688, 0.6641, 0.5974, 0.5513, 0.5181, 0.4938, 0.4759,
    0.9888, 0.7031, 0.5704, 0.4840, 0.4220, 0.3747, 0.3373, 0.3070
};

static inline float pbr_spec_albedo(float NoV, float perceptual) {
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
constant float pbr_fc_table[64] = {
    0.8800, 0.4623, 0.1859, 0.0609, 0.0145, 0.0019, 0.0001, 0.0000,
    0.7338, 0.4414, 0.1835, 0.0612, 0.0148, 0.0020, 0.0001, 0.0000,
    0.4433, 0.2974, 0.1530, 0.0587, 0.0165, 0.0030, 0.0002, 0.0000,
    0.2526, 0.1642, 0.0940, 0.0438, 0.0157, 0.0039, 0.0006, 0.0000,
    0.1465, 0.0893, 0.0511, 0.0260, 0.0111, 0.0036, 0.0007, 0.0000,
    0.0908, 0.0503, 0.0277, 0.0143, 0.0065, 0.0025, 0.0006, 0.0000,
    0.0617, 0.0300, 0.0156, 0.0078, 0.0036, 0.0015, 0.0004, 0.0000,
    0.0461, 0.0189, 0.0091, 0.0044, 0.0020, 0.0008, 0.0003, 0.0000
};

static inline float pbr_spec_fresnel(float NoV, float perceptual) {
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
static inline float3 pbr_cube_dir(float3 d) {
    return float3(d.x, d.z, -d.y);
}

// A tangent-space normal map applied without vertex tangents: the frame comes
// from the screen-space derivatives of the position and of the UVs.
// ⚠ GREEN IS NEGATED: `uv.y` runs DOWN the image here (glTF's convention, which
// the OBJ loader's flip of `vt` keeps), and a normal map's green points up it.
// ⚠ NOT MuJoCo's FRAME. Its Filament path builds the tangent from the normal
// alone, so there a map's bumps face an arbitrary way; here they face the way
// the map's author meant.
static inline float3 pbr_perturb_normal(float3 N, float3 P, float2 uv, float3 texel) {
    float3 dp1 = dfdx(P);
    float3 dp2 = dfdy(P);
    float2 duv1 = dfdx(uv);
    float2 duv2 = dfdy(uv);
    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = rsqrt(max(max(dot(T, T), dot(B, B)), 1e-20));
    float3 n = texel * 2.0 - 1.0;
    // ⚠ BOTH SIGNS ARE THE FRAMEBUFFER'S: Metal and Vulkan count screen y
    // downwards, which turns the derivative frame over (T and B both). With
    // green's own negation above, that leaves -T and +B. Checked on a dome lit
    // from +x and from +y: the lit side faces the light.
    return normalize(-T * (invmax * n.x) + B * (invmax * n.y) + N * n.z);
}

static inline float3 pbr_brdf(float3 N, float3 V, float3 L, float3 diffuse,
                              float3 f0, float alpha, float3 energy) {
    float3 H = normalize(V + L);
    float NoV = max(dot(N, V), 1e-4);
    float NoL = clamp(dot(N, L), 0.0, 1.0);
    float NoH = clamp(dot(N, H), 0.0, 1.0);
    float LoH = clamp(dot(L, H), 0.0, 1.0);
    float a2 = alpha * alpha;
    float dd = (NoH * a2 - NoH) * NoH + 1.0;
    float D = a2 / (3.14159265 * dd * dd);
    float vis = 0.5 / max(NoL * sqrt(NoV * NoV * (1.0 - a2) + a2)
                          + NoV * sqrt(NoL * NoL * (1.0 - a2) + a2), 1e-5);
    float3 F = f0 + (1.0 - f0) * pow(1.0 - LoH, 5.0);
    return (diffuse / 3.14159265 + D * vis * F * energy) * NoL;
}

// `mat_x`, `mat_y`: `obj_material.xy`, see the table above this block.
// Filament's `gtaoMultiBounce` (Jimenez et al. 2016): occlusion with the light
// that bounces back out of the occluded corner, by the surface's albedo. It is
// how an occlusion DIMS the environment's light there (`surface_light_indirect.fs`,
// the desktop default), in place of a plain product.
static inline float3 pbr_multi_bounce(float visibility, float3 albedo) {
    float3 a = 2.0404 * albedo - 0.3324;
    float3 b = -4.7951 * albedo + 0.6417;
    float3 c = 2.7552 * albedo + 0.6903;
    return max(float3(visibility), ((visibility * a + b) * visibility + c) * visibility);
}

// `ssao`: the screen-space ambient occlusion at this fragment (`pbr_ssao`), 1 without.
static inline float3 pbr_shade(constant SceneUniforms &scene, float3 N, float3 V,
                               float3 P, float3 base_lin, float mat_x, float mat_y,
                               float3 orm, float4 shadow_factor, float ssao,
                               texturecube<float> env_map, sampler env_sampler) {
    float3 diffuse;
    float3 f0;
    float perceptual;
    if (mat_x < 0.0 || mat_y < 0.0) {
        // `orm`: a map's occlusion, roughness and metallic (1 1 1 without one);
        // the last two MULTIPLY the material's factors, as glTF defines them.
        float roughness = (mat_x < 0.0 ? -mat_x - 1.0 : 1.0) * orm.g;
        float metallic = (mat_y < 0.0 ? -mat_y - 1.0 : 1.0) * orm.b;
        diffuse = base_lin * (1.0 - metallic);
        f0 = float3(0.04 * (1.0 - metallic)) + base_lin * metallic;
        perceptual = roughness;
    } else {
        float spec = 0.2 * mat_y;
        diffuse = base_lin * (1.0 - spec);
        f0 = float3(spec);
        perceptual = 1.0 - 0.1 * mat_x;
    }
    perceptual = clamp(perceptual, 0.045, 1.0);
    float alpha = perceptual * perceptual;
    // Filament's compensation for the energy a single-scattering lobe loses:
    // 1 + f0 (1 / E - 1). It is what keeps a rough metal from going dark.
    float3 energy = float3(1.0) + f0 * (1.0 / pbr_spec_albedo(max(dot(N, V), 1e-4), perceptual) - 1.0);

    float3 color = float3(0.0);
    int n = clamp(int(scene.camera_pos.w), 0, 4);
    for (int li = 0; li < n; li++) {
        float4 lpos = scene.light_pos[li];
        float4 ldir = scene.light_dir[li];
        float3 L;
        float att = 1.0;
        if (lpos.w > 0.5) {
            float3 d = lpos.xyz - P;
            float d2 = max(dot(d, d), 1e-4);
            L = d * rsqrt(d2);
            float range = max(scene.light_atten[li].w, 1e-3);
            float f = d2 / (range * range);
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
    // The headlight, as MuJoCo's viewer adds it (`studio/app.cc`): a directional
    // light along the camera's gaze, the model's headlight colour, no shadow.
    // `headlight_diffuse.w` is its intensity (`Renderer3D._build_scene_uniforms`).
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
        float3 dfg = float3(pbr_spec_fresnel(NoV, perceptual));
        dfg = dfg + f0 * (e_y - dfg);
        float max_lod = scene.fog_params.w;
        float3 R = mix(reflect(-V, N), N, alpha * alpha);
        float3 spec_env;
        float3 diff_env;
        if (max_lod < 0.0) {
            // MuJoCo's bundled environment (the fallback mode), kept as the
            // light a matte surface sends back by direction
            // (`cube_texture.fallback_irradiance`): read as it is for the
            // diffuse term, and, an approximation, along the reflected ray
            // for the specular one.
            // Its diffuse light is scaled by 0.2 (MuJoCo 4.2,
            // `filament.fallback.environment_light_diffuse_scale`).
            diff_env = 0.2 * env_map.sample(env_sampler, pbr_cube_dir(N), level(0.0)).rgb;
            spec_env = env_map.sample(env_sampler, pbr_cube_dir(R), level(0.0)).rgb;
        } else {
            float lod = max_lod * perceptual * (2.0 - perceptual);
            spec_env = env_map.sample(env_sampler, pbr_cube_dir(R), level(lod)).rgb;
            // Filament's `diffuseIrradiance` without spherical harmonics: four
            // taps of the last mip, one of ITS texels (a whole face) to each side
            // of the normal. Measured on a matte sphere under a red-above,
            // blue-below cube: Filament 209 114 172 near the top, one tap 225 114
            // 150, four taps 209 114 174.
            float3 t0 = cross(N, float3(0.0, 1.0, 0.0));
            if (dot(t0, t0) < 1e-6) {
                t0 = cross(N, float3(1.0, 0.0, 0.0));
            }
            t0 = normalize(t0);
            float3 t1 = cross(t0, N);
            diff_env = 0.25 * (env_map.sample(env_sampler, pbr_cube_dir(N - t0 - t1), level(max_lod)).rgb
                                    + env_map.sample(env_sampler, pbr_cube_dir(N + t0 - t1), level(max_lod)).rgb
                                    + env_map.sample(env_sampler, pbr_cube_dir(N + t0 + t1), level(max_lod)).rgb
                                    + env_map.sample(env_sampler, pbr_cube_dir(N - t0 + t1), level(max_lod)).rgb);
        }
        // Occlusion dims the environment only (never a direct light): the
        // smaller of the map's and the screen's, Lagarde's fit of it for the
        // specular term, and both through the multi-bounce curve.
        float ao = min(orm.r, ssao);
        float spec_ao = clamp(pow(NoV + ao, exp2(-16.0 * alpha - 1.0)) - 1.0 + ao, 0.0, 1.0);
        color += env_intensity * (pbr_multi_bounce(ao, diffuse) * diffuse * diff_env * (float3(1.0) - dfg)
                                  + pbr_multi_bounce(spec_ao, f0) * dfg * spec_env * energy);
    }
    return color;
}

// A planar mirror: what MuJoCo's Filament path adds to a plane or a box with
// `reflectance` (`pbr_reflect.mat`, `phong_*_reflect.mat`). The scene is drawn
// once more, mirrored, into `mirror_tex`; the surface adds that picture at its
// own place on the screen, weighted by Schlick's Fresnel term, AFTER lighting.
// `roughness` blurs it (17 taps over 32 texels at roughness 1); a classic
// material passes 0 for it and for `metallic`.
// The mirrored picture is drawn flipped left to right (so that no pipeline needs
// its winding reversed), hence the 0.5 - 0.5 x.
static inline float3 pbr_mirror(constant SceneUniforms &scene, float3 P, float3 N, float3 V,
                                float reflectance, float3 base_lin, float roughness,
                                float metallic, texture2d<float> mirror_tex,
                                sampler mirror_sampler) {
    float4 clip = scene.view_proj * float4(P, 1.0);
    float2 uv = float2(0.5 - 0.5 * clip.x / clip.w, 0.5 - 0.5 * clip.y / clip.w);
    float3 sum = mirror_tex.sample(mirror_sampler, uv).rgb;
    if (roughness > 0.0) {
        float2 texel = 1.0 / float2(mirror_tex.get_width(), mirror_tex.get_height());
        float radius = roughness * 32.0;
        const float2 taps[8] = {
            float2( 1.0,  0.0), float2(-1.0,  0.0), float2( 0.0,  1.0), float2( 0.0, -1.0),
            float2( 0.7,  0.7), float2(-0.7,  0.7), float2( 0.7, -0.7), float2(-0.7, -0.7)
        };
        for (int i = 0; i < 8; i++) {
            sum += mirror_tex.sample(mirror_sampler, uv + taps[i] * radius * texel).rgb;
            sum += mirror_tex.sample(mirror_sampler, uv + taps[i] * radius * 0.5 * texel).rgb;
        }
        sum /= 17.0;
    }
    float3 f0 = mix(float3(reflectance), base_lin, metallic);
    float3 fresnel = f0 + (float3(1.0) - f0) * pow(1.0 - max(dot(N, V), 1e-4), 5.0);
    // The picture holds exposed values; `radiance` is before exposure.
    return sum * fresnel * (1.0 / scene.headlight_specular.w);
}

// What a mirror's own colour keeps: the light it reflects does not reach its
// diffuse lobe, and a metal has none (MuJoCo 4.2, `pbr_reflect.mat`). At
// reflectance 1 the surface is a pure mirror whatever its colour.
static inline float pbr_mirror_keeps(float3 N, float3 V, float reflectance, float metallic) {
    float f = reflectance + (1.0 - reflectance) * pow(1.0 - max(dot(N, V), 1e-4), 5.0);
    return mix(max(1.0 - f, 0.0), 1.0, metallic);
}

// The screen-space ambient occlusion at a fragment: Filament's `evaluateSSAO`
// (`surface_ambient_occlusion.fs`) with low-quality upsampling, MuJoCo's
// default since 4.2: the half-resolution picture (`AO_FRAGMENT_MSL`), bilinear.
static inline float pbr_ssao(constant SceneUniforms &scene, float3 P, texture2d<float> ao_tex) {
    float4 clip = scene.view_proj * float4(P, 1.0);
    float2 size = float2(ao_tex.get_width(), ao_tex.get_height());
    // in texels, rows counted upwards as Filament counts them
    float2 st = float2(0.5 + 0.5 * clip.x / clip.w, 0.5 + 0.5 * clip.y / clip.w) * size - 0.5;
    float2 f = fract(st);
    int2 ij = int2(floor(st));
    int w1 = int(size.x) - 1;
    int h1 = int(size.y) - 1;
    int x0 = clamp(ij.x, 0, w1);
    int x1 = clamp(ij.x + 1, 0, w1);
    int y0 = clamp(h1 - ij.y, 0, h1);        // this texture's rows run downwards
    int y1 = clamp(h1 - ij.y - 1, 0, h1);
    return mix(mix(ao_tex.read(uint2(x0, y0)).r, ao_tex.read(uint2(x1, y0)).r, f.x),
               mix(ao_tex.read(uint2(x0, y1)).r, ao_tex.read(uint2(x1, y1)).r, f.x), f.y);
}
"""

# The per-object block, shared by every vertex shader that draws geometry.
# 128B — `gpu_types.OBJECT_UNIFORMS_BYTES`.
comptime _OBJECT_UNIFORMS_MSL = """
struct ObjectUniforms {
    float4x4 model;
    float4 color;
    float4 material;    // x=shininess, y=specular, z=has_texture (>0), w=emission
    float4 tex_params;  // xy = uv repeat, z = 1 for cube mapping
    float4 tex_scale;   // xyz scales the object-space position for the cube lookup
};
"""

# What the solid vertex shader hands the solid AND reflection fragments.
comptime _SOLID_VERTEX_OUT_MSL = """
struct VertexOut {
    float4 position  [[position]];
    float3 world_pos;
    float3 world_normal;
    float3 local_pos;
    float2 uv;
    float4 obj_color;
    float4 obj_material;
    float4 tex_params;
};
"""


# --- Solid Object Shaders (MuJoCo lighting + Shadows + Material) ---

comptime SOLID_VERTEX_MSL = """
#include <metal_stdlib>
using namespace metal;

struct VertexIn {
    float3 position [[attribute(0)]];
    float3 normal   [[attribute(1)]];
    float2 uv       [[attribute(2)]];
};

""" + _SOLID_VERTEX_OUT_MSL + _SCENE_UNIFORMS_MSL + _OBJECT_UNIFORMS_MSL + """

vertex VertexOut solid_vertex(
    VertexIn in [[stage_in]],
    constant SceneUniforms &scene [[buffer(0)]],
    constant ObjectUniforms &obj [[buffer(1)]]
) {
    VertexOut out;
    float4 world = obj.model * float4(in.position, 1.0);
    out.position = scene.view_proj * world;
    out.world_pos = world.xyz;
    // ⚠ A NORMAL IS A COVECTOR: it goes through the INVERSE TRANSPOSE of the
    // model's 3x3, which for columns a, b, c is [b x c, c x a, a x b] / det.
    // The cross products are that matrix up to the determinant, whose sign is
    // kept (a mirrored model) and whose size the fragment's normalize drops.
    // Through the model matrix itself, as this did, a scaled sphere (every
    // ellipsoid) was shaded with the unscaled sphere's normals.
    float3 ma = obj.model[0].xyz;
    float3 mb = obj.model[1].xyz;
    float3 mc = obj.model[2].xyz;
    float3 bc = cross(mb, mc);
    float flip = dot(ma, bc) < 0.0 ? -1.0 : 1.0;
    out.world_normal = flip * (bc * in.normal.x + cross(mc, ma) * in.normal.y
                               + cross(ma, mb) * in.normal.z);
    out.local_pos = in.position * obj.tex_scale.xyz;
    out.uv = in.uv;
    out.obj_color = obj.color;
    out.obj_material = obj.material;
    // A mirror (`material.z < 0`, see `_PBR_MSL`) reflects on its local +Z face
    // only, as Filament gates a box: the other faces get the plain flag back.
    if (obj.material.z < 0.0 && in.normal.z < 0.99) {
        out.obj_material.z = -obj.material.z > 2.5 ? 1.0 : 0.0;
    }
    out.tex_params = obj.tex_params;
    return out;
}
"""

comptime _SHADOW_SAMPLE_MSL = """
// Up to four shadow maps in ONE texture: the whole of it for one casting
// light, a quarter each for two to four (`Renderer3D._build_light_view_proj`).
struct ShadowUniforms {
    float4x4 light_view_proj[4];
    float4 tile[4];  // xy the map's corner in the texture (uv), z its side (1 = all of it), w its depth bias
    float4 params;   // x=shadow_intensity, y=number of maps, z=the texture's size
};

static inline float compute_shadow_one(float3 world_pos,
                                       constant ShadowUniforms &shadow, int k,
                                       depth2d<float> shadow_map,
                                       sampler shadow_sampler) {
    float4 light_pos = shadow.light_view_proj[k] * float4(world_pos, 1.0);
    float3 proj = light_pos.xyz / light_pos.w;

    // Map NDC [-1,1] XY to UV [0,1]
    float2 shadow_uv = proj.xy * 0.5 + 0.5;
    shadow_uv.y = 1.0 - shadow_uv.y;  // Metal Y-flip

    // Check if outside shadow map bounds
    if (shadow_uv.x < 0.0 || shadow_uv.x > 1.0 || shadow_uv.y < 0.0 || shadow_uv.y > 1.0 || proj.z < 0.0 || proj.z > 1.0) {
        return 1.0;  // Lit (outside shadow frustum)
    }

    float bias = shadow.tile[k].w;
    float current_depth = proj.z - bias;
    // into this light's part of the texture
    shadow_uv = shadow.tile[k].xy + shadow_uv * shadow.tile[k].z;

    // 3x3 PCF for soft shadows
    float shadow_val = 0.0;
    // ⚠ THE REAL MAP SIZE, from `<visual quality shadowsize=>`. This was
    // hardcoded to 4096 while `quadruped escape` asks for 2048, so every PCF
    // tap landed half a texel from where it meant to. Zero means "not set" —
    // fall back rather than divide by it.
    float smap = shadow.params.z > 0.5 ? shadow.params.z : 4096.0;
    float texel_size = 1.0 / smap;

    for (int x = -1; x <= 1; x++) {
        for (int y = -1; y <= 1; y++) {
            float2 offset = float2(float(x), float(y)) * texel_size;
            shadow_val += shadow_map.sample_compare(shadow_sampler, shadow_uv + offset, current_depth);
        }
    }
    shadow_val /= 9.0;

    // Mix between full shadow and lit based on intensity
    float intensity = shadow.params.x;
    return 1.0 - intensity * (1.0 - shadow_val);
}

// The four maps' answers for a fragment (1 = lit); see `mj_shadow_of`.
static inline float4 compute_shadow(float3 world_pos,
                                    constant ShadowUniforms &shadow,
                                    depth2d<float> shadow_map,
                                    sampler shadow_sampler) {
    float4 maps = float4(1.0);
    int n = int(shadow.params.y + 0.5);
    if (n > 0) { maps.x = compute_shadow_one(world_pos, shadow, 0, shadow_map, shadow_sampler); }
    if (n > 1) { maps.y = compute_shadow_one(world_pos, shadow, 1, shadow_map, shadow_sampler); }
    if (n > 2) { maps.z = compute_shadow_one(world_pos, shadow, 2, shadow_map, shadow_sampler); }
    if (n > 3) { maps.w = compute_shadow_one(world_pos, shadow, 3, shadow_map, shadow_sampler); }
    return maps;
}
"""

comptime SOLID_FRAGMENT_MSL = """
#include <metal_stdlib>
using namespace metal;

""" + _SOLID_VERTEX_OUT_MSL + _SCENE_UNIFORMS_MSL + _MJ_SHADE_MSL + _PBR_MSL + _SHADOW_SAMPLE_MSL + """

fragment float4 solid_fragment(
    VertexOut in [[stage_in]],
    constant SceneUniforms &scene [[buffer(0)]],
    constant ShadowUniforms &shadow [[buffer(1)]],
    depth2d<float> shadow_map [[texture(0)]],
    sampler shadow_sampler [[sampler(0)]],
    texture2d<float> obj_texture [[texture(1)]],
    sampler obj_sampler [[sampler(1)]],
    texturecube<float> env_map [[texture(2)]],
    sampler env_sampler [[sampler(2)]],
    texture2d<float> orm_texture [[texture(3)]],
    sampler orm_sampler [[sampler(3)]],
    texture2d<float> normal_texture [[texture(4)]],
    sampler normal_sampler [[sampler(4)]],
    texture2d<float> mirror_tex [[texture(5)]],
    sampler mirror_sampler [[sampler(5)]],
    texture2d<float> ao_tex [[texture(6)]],
    sampler ao_sampler [[sampler(6)]]
) {
    float3 N = normalize(in.world_normal);
    float3 V = normalize(scene.camera_pos.xyz - in.world_pos);

    // Per-object material properties
    float mat_shininess = in.obj_material.x;
    float mat_specular = in.obj_material.y;
    float has_texture = in.obj_material.z;     // >0 = sample obj_texture
    float mirror_refl = 0.0;                   // >0 = this face is a mirror (see `_PBR_MSL`)
    if (has_texture < 0.0) {
        float packed = -has_texture;
        has_texture = packed > 2.5 ? 1.0 : 0.0;
        mirror_refl = packed - (packed > 2.5 ? 3.0 : 1.0);
    }
    float mat_emission = in.obj_material.w;

    // ⚠ LIGHT FIRST, TEXTURE SECOND — `GL_MODULATE` with the default
    // single-colour specular (`render_gl3.c:699`). OpenGL lights the vertex
    // colour, clamps the sum (highlight included) to [0,1], and only then
    // multiplies by the texel. Texturing first and adding the highlight on
    // top made every textured surface brighter than MuJoCo's by its
    // specular term — ~7% on LIBERO's wood table.
    float4 base_color = in.obj_color;
    float4 shadow_factor = compute_shadow(in.world_pos, shadow, shadow_map, shadow_sampler);

    // The physically based mode: see `_PBR_MSL`. Texture first here, then light.
    if (scene.headlight_specular.w != 0.0) {
        float3 base_lin = base_color.rgb;
        if (has_texture > 0.5) {
            float2 puv = in.uv * in.tex_params.xy;
            if (in.tex_params.z > 0.5) {
                puv = mj_cube_uv(in.local_pos);
            }
            float4 texel = obj_texture.sample(obj_sampler, puv);
            base_lin *= texel.rgb;
            base_color.a *= texel.a;
        }
        // The maps of a metallic-roughness material, on the mesh's own UVs:
        // `tex_params.w` says which the draw carries (1 = ORM, 2 = normal).
        float3 orm = float3(1.0);
        float3 Np = N;
        float map_flags = in.tex_params.w;
        if (map_flags > 0.5) {
            float2 muv = in.uv * in.tex_params.xy;
            if (fmod(map_flags, 2.0) > 0.5) {
                orm = orm_texture.sample(orm_sampler, muv).rgb;
            }
            if (map_flags > 1.5) {
                Np = pbr_perturb_normal(N, in.world_pos, muv,
                                        normal_texture.sample(normal_sampler, muv).rgb);
            }
        }
        float ssao = scene.fog_params.z > 1.5 ? pbr_ssao(scene, in.world_pos, ao_tex) : 1.0;
        bool mirror_mr = mat_shininess < 0.0 || mat_specular < 0.0;
        float mirror_metal = mirror_mr ? (mat_specular < 0.0 ? -mat_specular - 1.0 : 1.0) * orm.b : 0.0;
        float kept = mirror_refl > 0.0 ? pbr_mirror_keeps(Np, V, mirror_refl, mirror_metal) : 1.0;
        float3 radiance = pbr_shade(scene, Np, V, in.world_pos, base_lin * kept,
                                    mat_shininess, mat_specular, orm, shadow_factor, ssao,
                                    env_map, env_sampler);
        // Emission, as measured in MuJoCo's Filament path: it is added AFTER
        // exposure (so the camera's exposure does not scale it), at
        // 0.3 * emission (`filament.phong.emissive_multiplier`). A
        // metallic-roughness material glows
        // WHITE (its emissive texture defaults to white, the base colour is
        // not in the product); a classic one glows its base colour factor.
        float pbr_emis = in.obj_material.w;
        float gain = scene.headlight_specular.w;
        if (pbr_emis > 0.0) {
            float3 glow = mat_shininess < 0.0 ? float3(1.0) : in.obj_color.rgb;
            // (`gain` is minus the exposure in a mirror's own pass)
            radiance += glow * (pbr_emis * 0.3 / abs(gain));
        }
        if (mirror_refl > 0.0 && fmod(scene.fog_params.z, 2.0) > 0.5) {
            float m_rough = mirror_mr ? (mat_shininess < 0.0 ? -mat_shininess - 1.0 : 1.0) * orm.g : 0.0;
            radiance += pbr_mirror(scene, in.world_pos, Np, V, mirror_refl, base_lin, m_rough,
                                   mirror_metal, mirror_tex, mirror_sampler);
        }
        return float4(pbr_display(radiance, gain, scene.headlight_ambient.w > 0.5), base_color.a);
    }

    float3 color = mj_shade(scene, N, V, in.world_pos, base_color.rgb,
                            mat_specular, mat_shininess, mat_emission, shadow_factor);
    if (has_texture > 0.5) {
        float2 uv = in.uv * in.tex_params.xy;
        if (in.tex_params.z > 0.5) {
            uv = mj_cube_uv(in.local_pos);
        }
        float4 tex_color = obj_texture.sample(obj_sampler, uv);
        color = color * tex_color.rgb;
        base_color.a *= tex_color.a;
    }

    // Linear fog: blend towards fog color (use skybox-like grey) based on distance
    float fog_start = scene.fog_params.x;
    float fog_end = scene.fog_params.y;
    if (fog_end > fog_start) {
        float dist = length(in.world_pos - scene.camera_pos.xyz);
        float fog_factor = clamp((dist - fog_start) / (fog_end - fog_start), 0.0, 1.0);
        float3 fog_color = float3(0.5, 0.495, 0.48);  // match typical skybox
        color = mix(color, fog_color, fog_factor);
    }

    return float4(color, base_color.a);
}
"""

# --- Ground Shaders (Procedural Checkerboard / texture + Shadows) ---

comptime _GROUND_VERTEX_OUT_MSL = """
struct VertexOut {
    float4 position  [[position]];
    float3 world_pos;
    float3 world_normal;
    float2 uv;
    float4 obj_material;
    float4 horizon;   // xy from the disk's centre, z its radius (0 = no disk), w the haze ratio
    float4 haze;      // rgb the haze's radiance, a its opacity
    float cut;        // >0: this draw is the disk's far part, nothing nearer than this (a square)
};
"""

comptime GROUND_VERTEX_MSL = """
#include <metal_stdlib>
using namespace metal;

struct VertexIn {
    float3 position [[attribute(0)]];
    float3 normal   [[attribute(1)]];
    float2 uv       [[attribute(2)]];
};

""" + _GROUND_VERTEX_OUT_MSL + _SCENE_UNIFORMS_MSL + _OBJECT_UNIFORMS_MSL + """

vertex VertexOut ground_vertex(
    VertexIn in [[stage_in]],
    constant SceneUniforms &scene [[buffer(0)]],
    constant ObjectUniforms &obj [[buffer(1)]]
) {
    VertexOut out;
    float4 world = obj.model * float4(in.position, 1.0);
    out.position = scene.view_proj * world;
    // `tex_params.z`: a hair of depth behind what lies on the plane, set per
    // draw in the physically based mode (`Renderer3D._draw_ground_phase`). The
    // plane is drawn there as one quad 200 m across, and depth interpolated
    // over a quad that size is not exact to the millimetre: a floor slab 1 mm
    // above it showed through in patches.
    out.position.z += obj.tex_params.z * out.position.w;
    out.world_pos = world.xyz;
    out.world_normal = float3(0.0, 0.0, 1.0);
    // A plane's texture coordinates, MuJoCo's: repeats per metre in
    // `ground_params.xy`, the anchor in `tex_params.xy`, the image's top
    // towards +y. Only the texture mode reads them.
    out.uv = float2(world.x * scene.ground_params.x + obj.tex_params.x,
                    obj.tex_params.y - world.y * scene.ground_params.y);
    out.obj_material = obj.material;
    // The horizon disk of the physically based mode (`Renderer3D._apply_pbr_horizon`):
    // the plane's own uniforms carry it, `tex_scale` and `color`, which a plane
    // otherwise does not use.
    out.horizon = float4(world.xy - obj.model[3].xy, obj.tex_scale.x, obj.tex_scale.y);
    out.haze = float4(obj.color.rgb, obj.tex_scale.z);
    out.cut = obj.tex_params.w;
    return out;
}
"""

comptime GROUND_FRAGMENT_MSL = """
#include <metal_stdlib>
using namespace metal;

""" + _GROUND_VERTEX_OUT_MSL + _SCENE_UNIFORMS_MSL + _MJ_SHADE_MSL + _PBR_MSL + _SHADOW_SAMPLE_MSL + """

fragment float4 ground_fragment(
    VertexOut in [[stage_in]],
    constant SceneUniforms &scene [[buffer(0)]],
    constant ShadowUniforms &shadow [[buffer(1)]],
    depth2d<float> shadow_map [[texture(0)]],
    sampler shadow_sampler [[sampler(0)]],
    texture2d<float> ground_texture [[texture(1)]],
    sampler ground_tex_sampler [[sampler(1)]],
    texturecube<float> env_map [[texture(2)]],
    sampler env_sampler [[sampler(2)]],
    texture2d<float> mirror_tex [[texture(3)]],
    sampler mirror_sampler [[sampler(3)]],
    texture2d<float> ao_tex [[texture(4)]],
    sampler ao_sampler [[sampler(4)]]
) {
    // Ground color — three modes based on ground_params encoding:
    //   ground_params.z > 1.5: texture mode, xy = texture repeats PER METRE
    //   ground_params.x < 0: solid color mode, color = abs(ground_params.xyz)
    //   else: checker mode, light tile = ground_params.xyz
    // Note: ground_params.w is reserved for ground_z (reflection clipping)
    float3 base_color;

    if (scene.ground_params.z > 1.5) {
        // Texture mode. ⚠ WORLD-SPACE, NOT MESH UV: MuJoCo tiles a plane in
        // the plane's own units (`texrepeat` over its `size`, or per unit
        // with `texuniform`), and the ground quad here is a 24 m mesh whose
        // extent has nothing to do with the plane's. `draw_ground_grid`
        // converts the material to repeats per metre.
        // `in.uv` is MuJoCo's mapping, worked out by the vertex stage from
        // the world position: see `draw_ground_grid`.
        float2 tex_uv = in.uv;
        float4 tex_color = ground_texture.sample(ground_tex_sampler, tex_uv);
        base_color = tex_color.rgb;
    } else if (scene.ground_params.x < -0.001) {
        // Solid color mode (no texture defined in XML, use geom rgba)
        base_color = -scene.ground_params.xyz;
    } else {
        // Checkerboard pattern
        float3 checker_color1 = float3(0.35, 0.35, 0.38);  // Light tile (default)
        float3 checker_color2 = float3(0.22, 0.22, 0.25);  // Dark tile (default)

        // Use ground_params.xyz as light tile color (rgb2), dark tile = black (rgb1)
        // Matches MuJoCo checker: rgb1=(0,0,0) black, rgb2=(0.8,0.8,0.8) grey
        if (scene.ground_params.x > 0.001 || scene.ground_params.y > 0.001 || scene.ground_params.z > 0.001) {
            checker_color1 = scene.ground_params.xyz;  // Light tile = rgb2
            checker_color2 = float3(0.0, 0.0, 0.0);   // Dark tile = black (rgb1)
        }

        float tile_size = 1.0;
        float2 tile = floor(in.world_pos.xy / tile_size);
        float checker = fmod(tile.x + tile.y, 2.0);
        checker = abs(checker);

        base_color = mix(checker_color1, checker_color2, checker);
    }

    // The same light model as every other surface. ⚠ A TEXTURED FLOOR IS LIT
    // TOO: it used to draw its texels unshaded ("the texture contains its own
    // shading"), which made a light-grey plank tile glow under a scene whose
    // spots never reach the floor — MuJoCo shows it dark.
    // Lit white, clamped per pass in `mj_shade`, then modulated — `GL_MODULATE`, as for solids.
    float4 shadow_factor = compute_shadow(in.world_pos, shadow, shadow_map, shadow_sampler);
    float3 N = float3(0.0, 0.0, 1.0);
    float3 V = normalize(scene.camera_pos.xyz - in.world_pos);

    // The physically based mode: see `_PBR_MSL`. A plain colour is linear, and
    // a texture's texels are used as the sampler gives them.
    if (scene.headlight_specular.w != 0.0) {
        float3 base_lin = base_color;
        float mx = in.obj_material.x;
        float my = in.obj_material.y;
        bool mr = mx < 0.0 || my < 0.0;
        float m_metal = mr ? (my < 0.0 ? -my - 1.0 : 1.0) : 0.0;
        float kept = in.obj_material.z < 0.0
                     ? pbr_mirror_keeps(N, V, -in.obj_material.z - 1.0, m_metal) : 1.0;
        float ssao = scene.fog_params.z > 1.5 ? pbr_ssao(scene, in.world_pos, ao_tex) : 1.0;
        float3 radiance = pbr_shade(scene, N, V, in.world_pos, base_lin * kept,
                                    in.obj_material.x, in.obj_material.y, float3(1.0),
                                    shadow_factor, ssao, env_map, env_sampler);
        // The plane as a mirror: `obj_material.z = -(1 + reflectance)`, see `pbr_mirror`.
        if (in.obj_material.z < 0.0 && fmod(scene.fog_params.z, 2.0) > 0.5) {
            radiance += pbr_mirror(scene, in.world_pos, N, V, -in.obj_material.z - 1.0, base_lin,
                                   mr ? (mx < 0.0 ? -mx - 1.0 : 1.0) : 0.0,
                                   m_metal, mirror_tex, mirror_sampler);
        }
        // No fade into the sky here: the quad is the plane (its own size, or
        // 200 m across when it is infinite, as Filament draws it).
        // Under a sky an infinite plane is a DISK beneath the camera instead
        // (`renderable.cc`, radius 0.7 x the far plane), and its outer part
        // goes into the haze: MuJoCo's haze is an inverted cone from the
        // disk at (1 - ratio) x radius, opacity 0, up to the rim as the eye
        // sees it, opacity 1 (`haze.mat`). Along a ray from the eye to the
        // ground at distance rho that is the fraction below. The other half
        // of the band, above the rim, is in the sky's shader.
        if (in.horizon.z > 0.0) {
            float rho = length(in.horizon.xy);
            float rim = in.horizon.z;
            float ratio = in.horizon.w;
            // (the disk is two draws: the near square with its hair of depth,
            // and the rest, cut out where the square is)
            if (rho > rim || max(abs(in.horizon.x), abs(in.horizon.y)) < in.cut) {
                discard_fragment();
            }
            if (scene.headlight_specular.w > 0.0 && ratio > 0.0) {   // not in a mirror's picture
                float t = clamp((rho - (1.0 - ratio) * rim)
                                / (rim * ratio * ratio / (1.0 + ratio) + rho * ratio / (1.0 + ratio)),
                                0.0, 1.0);
                radiance = mix(radiance, in.haze.rgb, t * in.haze.a);
            }
        }
        return float4(pbr_display(radiance, scene.headlight_specular.w, scene.headlight_ambient.w > 0.5), 1.0);
    }

    float3 lit = mj_shade(scene, N, V, in.world_pos, float3(1.0),
                          in.obj_material.y, in.obj_material.x, in.obj_material.w,
                          shadow_factor);
    base_color = lit * base_color;

    // Linear fog
    float fog_start = scene.fog_params.x;
    float fog_end = scene.fog_params.y;
    if (fog_end > fog_start) {
        float fog_dist = length(in.world_pos - scene.camera_pos.xyz);
        float fog_factor = clamp((fog_dist - fog_start) / (fog_end - fog_start), 0.0, 1.0);
        float3 fog_color = float3(0.5, 0.495, 0.48);
        base_color = mix(base_color, fog_color, fog_factor);
    }

    // Distance fade for a smooth ground edge. This one STAYS: without it the
    // finite ground quad ends in a hard line against the sky.
    float dist = length(in.world_pos.xy - scene.camera_pos.xy);
    float edge_fade = 1.0 - smoothstep(8.0, 12.0, dist);

    // ⚠ THE GROUND IS OPAQUE. It used to be alpha 0.55 (0.95 textured) so the
    // reflection pass, drawn UNDERNEATH it, would show through — and what
    // showed through was not only the reflection. Where no reflected geometry
    // existed, the remaining 45% was the SKYBOX, so the starfield was visible
    // THROUGH THE FLOOR. MuJoCo's floor is opaque and its `reflectance` blends
    // the reflection ON TOP; `render_frame` now does the same, so nothing here
    // needs to be see-through.
    return float4(base_color, edge_fade);
}
"""

# --- Line Shaders (Flat Color) ---

comptime LINE_VERTEX_MSL = """
#include <metal_stdlib>
using namespace metal;

struct VertexIn {
    float3 position [[attribute(0)]];
};

struct VertexOut {
    float4 position [[position]];
};

struct LineUniforms {
    float4x4 view_proj;
    float4 color;
};

vertex VertexOut line_vertex(
    VertexIn in [[stage_in]],
    constant LineUniforms &uniforms [[buffer(0)]]
) {
    VertexOut out;
    out.position = uniforms.view_proj * float4(in.position, 1.0);
    return out;
}
"""

comptime LINE_FRAGMENT_MSL = """
#include <metal_stdlib>
using namespace metal;

struct LineUniforms {
    float4x4 view_proj;
    float4 color;
};

fragment float4 line_fragment(
    constant LineUniforms &uniforms [[buffer(0)]]
) {
    return uniforms.color;
}
"""

# --- Shadow Map Shaders (Depth-Only Pass) ---

comptime SHADOW_VERTEX_MSL = """
#include <metal_stdlib>
using namespace metal;

struct VertexIn {
    float3 position [[attribute(0)]];
    float3 normal   [[attribute(1)]];
    float2 uv       [[attribute(2)]];
};

struct VertexOut {
    float4 position [[position]];
};

""" + _SCENE_UNIFORMS_MSL + _OBJECT_UNIFORMS_MSL + """

vertex VertexOut shadow_vertex(
    VertexIn in [[stage_in]],
    constant SceneUniforms &scene [[buffer(0)]],
    constant ObjectUniforms &obj [[buffer(1)]]
) {
    VertexOut out;
    float4 world = obj.model * float4(in.position, 1.0);
    out.position = scene.view_proj * world;
    return out;
}
"""

comptime SHADOW_FRAGMENT_MSL = """
#include <metal_stdlib>
using namespace metal;

// Minimal fragment shader for depth-only pass
fragment void shadow_fragment() {
    // Depth is written automatically; no color output needed
}
"""

# --- Ambient occlusion of the physically based mode ---
#
# A port of Filament's scalable ambient obscurance at the settings MuJoCo gives
# it (`scene_view.cc`: on by default, quality, low-pass filter and upsampling
# all `ultra`), read at the revision MuJoCo 4.0.1 pins
# (`references/filament-1.79.0-ssao/`: `sao.mat`, `saoImpl.fs`, `geometry.fs`,
# `bilateralBlur.mat`, `PostProcessManager.cpp`):
#
#   1. the scene's depth at HALF resolution (`Renderer3D._draw_ao_passes`);
#   2. `ao_fragment`: 32 taps on a spiral of 14 turns inside the disk a 0.3 m
#      sphere projects to, each tap's obscurance max(0, v.n - 0.0005 z) /
#      (v.v + 0.03^2) weighted by (1 - v.v / 0.3^2)^2; the sum times
#      2 pi 0.03 / 32, its square root, and 1 minus that SQUARED is the
#      visibility. Written beside the fragment's depth in 16 bits;
#   3. `ao_blur_fragment`, across then down: 23 taps, a gaussian of deviation
#      4 texels, each tap weighted by how close its depth is (5 cm);
#   4. the surface reads it through `pbr_ssao` and dims the environment's light.
#
# ⚠ COORDINATES. Filament's uv has its origin at the bottom left and its view
# space looks along -z; the textures here have their first row at the top. The
# code below keeps Filament's two conventions (so its cross products and its
# signs are its own) and converts only where a texel is read.
#
# Not ported: the depth's mip chain (a far tap reads level 0 here, a coarser
# level there), bent normals, the cone-traced contact shadows (off by default).
# ⚠ BOTH HAVE A GLSL TWIN: `shaders/ao.frag.glsl`, `shaders/ao_blur.frag.glsl`.
comptime _AO_COMMON_MSL = """
#include <metal_stdlib>
using namespace metal;

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

struct AoUniforms {
    float4 resolution;   // this pass's target: width, height, 1 / width, 1 / height
    float4 proj;         // xy 2 tan(fov / 2) across and up, z projection scale x radius, w 1 / the packing distance
    float4 depth;        // view distance = y / (x - depth)
    float4 blur;         // xy the step along the blur's axis, in uv; z packing distance / 0.05
};

static inline float2 ao_pack(float normalized) {
    float z = clamp(normalized, 0.0, 1.0);
    float t = floor(256.0 * z);
    return float2(t * (1.0 / 256.0), 256.0 * z - t);
}

static inline float ao_unpack(float2 d) {
    return d.x * (256.0 / 257.0) + d.y * (1.0 / 257.0);
}

static inline float ao_noise(float2 w) {
    return fract(52.9829189 * fract(dot(w, float2(0.06711056, 0.00583715))));
}
"""

comptime AO_FRAGMENT_MSL = _AO_COMMON_MSL + """
// The depth buffer's value at a uv counted Filament's way (origin bottom left),
// nearest texel, clamped at the edges.
static inline float ao_depth_at(depth2d<float> depth_tex, float2 uvf, float2 res) {
    int2 p = int2(floor(float2(uvf.x, 1.0 - uvf.y) * res));
    p = clamp(p, int2(0), int2(res) - 1);
    return depth_tex.read(uint2(p));
}

// The uv of the centre of the texel `ao_depth_at` reads there. A sample's
// position is rebuilt HERE, where its depth was taken: at the sample's own uv
// it is off the surface, and a bare floor then darkens itself by a quarter
// (Filament until 1.80, so MuJoCo until 4.2; `ssaoUtils.fs`, `depthTexelUV`).
static inline float2 ao_texel_uv(float2 uvf, float2 res) {
    float2 p = clamp(floor(float2(uvf.x, 1.0 - uvf.y) * res), float2(0.0), res - 1.0);
    return float2((p.x + 0.5) / res.x, 1.0 - (p.y + 0.5) / res.y);
}

// View-space z (negative in front of the camera) of a depth buffer value.
static inline float ao_linear(constant AoUniforms &u, float d) {
    return -u.depth.y / max(u.depth.x - d, 1.0 / 16777216.0);
}

static inline float3 ao_position(constant AoUniforms &u, float2 uvf, float z) {
    return float3((0.5 - uvf) * u.proj.xy * z, z);
}

fragment float4 ao_fragment(
    VertexOut in [[stage_in]],
    constant AoUniforms &u [[buffer(0)]],
    depth2d<float> depth_tex [[texture(0)]],
    sampler depth_sampler [[sampler(0)]]
) {
    float2 res = u.resolution.xy;
    float2 texel = u.resolution.zw;
    float2 uvf = float2(in.position.x * texel.x, 1.0 - in.position.y * texel.y);
    float depth = ao_depth_at(depth_tex, uvf, res);
    if (depth >= 1.0) {
        return float4(1.0);                 // nothing drawn here: the sky
    }
    float3 origin = ao_position(u, uvf, ao_linear(u, depth));

    // `computeViewSpaceNormalHighQ`: on each axis, the neighbour whose depth
    // continues the surface best
    float2 dx = float2(texel.x, 0.0);
    float2 dy = float2(0.0, texel.y);
    float4 H = float4(ao_depth_at(depth_tex, uvf - dx, res), ao_depth_at(depth_tex, uvf + dx, res),
                      ao_depth_at(depth_tex, uvf - dx * 2.0, res), ao_depth_at(depth_tex, uvf + dx * 2.0, res));
    float2 he = abs((2.0 * H.xy - H.zw) - depth);
    float3 pos_l = ao_position(u, uvf - dx, ao_linear(u, H.x));
    float3 pos_r = ao_position(u, uvf + dx, ao_linear(u, H.y));
    float3 dpdx = he.x < he.y ? origin - pos_l : pos_r - origin;
    float4 Vd = float4(ao_depth_at(depth_tex, uvf - dy, res), ao_depth_at(depth_tex, uvf + dy, res),
                       ao_depth_at(depth_tex, uvf - dy * 2.0, res), ao_depth_at(depth_tex, uvf + dy * 2.0, res));
    float2 ve = abs((2.0 * Vd.xy - Vd.zw) - depth);
    float3 pos_d = ao_position(u, uvf - dy, ao_linear(u, Vd.x));
    float3 pos_u = ao_position(u, uvf + dy, ao_linear(u, Vd.y));
    float3 dpdy = ve.x < ve.y ? origin - pos_d : pos_u - origin;
    float3 normal = normalize(cross(dpdx, dpdy));

    // `scalableAmbientObscurance`, quality low (MuJoCo's default since 4.2)
    const float samples = 7.0;
    const float inv_samples = 1.0 / (7.0 - 0.5);
    const float turns = 3.0;
    const float radius = 0.3;
    const float peak = 0.03;                // 0.1 x radius
    float noise = ao_noise(float2(in.position.x, res.y - in.position.y));
    float angle0 = (6.28318530718 * 2.4) * noise;
    float2 tap = float2(cos(angle0), sin(angle0));
    float inc = inv_samples * turns * 6.28318530718;
    float2 step_cs = float2(cos(inc), sin(inc));
    float disk = -(u.proj.z / origin.z);    // the sphere's radius on the screen, in texels
    float sum = 0.0;
    for (float i = 0.0; i < samples; i += 1.0) {
        float r = (i + noise + 0.5) * inv_samples;
        float ss = max(1.0, r * r * disk);
        float2 uvs = uvf + (ss * tap) * texel;
        float3 p = ao_position(u, ao_texel_uv(uvs, res), ao_linear(u, ao_depth_at(depth_tex, uvs, res)));
        float3 v = p - origin;
        float vv = dot(v, v);
        float vn = dot(v, normal);
        float w = max(0.0, 1.0 - vv * (1.0 / (radius * radius)));
        sum += w * w * max(0.0, vn + origin.z * 0.0005) / (vv + peak * peak);
        tap = float2(step_cs.x * tap.x - step_cs.y * tap.y, step_cs.y * tap.x + step_cs.x * tap.y);
    }
    float occlusion = sqrt(sum * (6.28318530718 * peak / samples));
    float visibility = clamp(1.0 - occlusion, 0.0, 1.0);
    return float4(visibility * visibility, ao_pack(-origin.z * u.proj.w), 1.0);
}
"""

comptime AO_BLUR_FRAGMENT_MSL = _AO_COMMON_MSL + """
static inline float3 ao_tap(texture2d<float> ao_in, float2 uv, float2 res) {
    int2 p = clamp(int2(floor(uv * res)), int2(0), int2(res) - 1);
    return ao_in.read(uint2(p)).rgb;
}

fragment float4 ao_blur_fragment(
    VertexOut in [[stage_in]],
    constant AoUniforms &u [[buffer(0)]],
    texture2d<float> ao_in [[texture(0)]],
    sampler ao_in_sampler [[sampler(0)]]
) {
    float2 res = u.resolution.xy;
    float2 uv = in.position.xy * u.resolution.zw;
    float3 data = ao_tap(ao_in, uv, res);
    if (data.g * data.b == 1.0) {
        return float4(data, 1.0);           // the sky
    }
    // `bilateralBlur.mat`: the centre apart, it takes no part in the bilateral weighting
    float depth = ao_unpack(data.gb);
    float total = 1.0;
    float sum = data.r;
    float2 offset = u.blur.xy;
    for (int i = 1; i < 6; i++) {           // an 11-tap kernel, deviation 4
        float weight = exp(-float(i * i) / 32.0);
        float3 a = ao_tap(ao_in, uv + offset, res);
        float da = (ao_unpack(a.gb) - depth) * u.blur.z;
        float wa = weight * max(0.0, 1.0 - da * da);
        sum += a.r * wa;
        total += wa;
        float3 b = ao_tap(ao_in, uv - offset, res);
        float db = (ao_unpack(b.gb) - depth) * u.blur.z;
        float wb = weight * max(0.0, 1.0 - db * db);
        sum += b.r * wb;
        total += wb;
        offset += u.blur.xy;
    }
    float ao = sum / total + (ao_noise(in.position.xy) - 0.5) / 255.0;
    return float4(ao, data.gb, 1.0);
}
"""

# --- Reflection Shaders (Z-Flipped, Darkened, Semi-Transparent) ---

comptime REFLECTION_FRAGMENT_MSL = """
#include <metal_stdlib>
using namespace metal;

""" + _SOLID_VERTEX_OUT_MSL + _SCENE_UNIFORMS_MSL + _MJ_SHADE_MSL + """

fragment float4 reflection_fragment(
    VertexOut in [[stage_in]],
    constant SceneUniforms &scene [[buffer(0)]]
) {
    // Discard fragments above the ground plane
    float ground_z = scene.ground_params.w;
    if (in.world_pos.z > ground_z + 0.001) {
        discard_fragment();
    }

    float3 N = normalize(in.world_normal);
    float3 V = normalize(scene.camera_pos.xyz - in.world_pos);
    // Unshadowed and untextured — the reflection is a hint, not a second
    // render, and it is blended at 0.2 below.
    float3 color = mj_shade(scene, N, V, in.world_pos, in.obj_color.rgb,
                            in.obj_material.y, in.obj_material.x,
                            in.obj_material.w, float4(1.0));

    // ⚠ ALPHA IS THE REFLECTANCE, and it is the ONLY attenuation. The colour
    // used to be pre-darkened (`color *= 0.35`) as well as blended at 0.35,
    // which double-counted: MuJoCo's mirror term is
    // `floor*(1-reflectance) + reflected*reflectance`, one factor, not two.
    //
    // The plane material's `reflectance`, carried in `fog_params.z`. It was a
    // constant 0.2 (dm_control's `grid` material) until LIBERO's floor, whose
    // material says 0, showed a ghost robot under the table.
    float alpha = scene.fog_params.z;

    // Fade out near the edges of the ground. ⚠ LOAD-BEARING NOW THAT THIS PASS
    // RUNS WITH THE DEPTH TEST OFF (see `render_frame` Phase B2): nothing else
    // stops a reflection from painting onto the sky past the ground's rim. Its
    // 6→10 fade sits INSIDE the ground's 8→12, so the reflection is always gone
    // before the floor it is supposed to be lying on is.
    float dist = length(in.world_pos.xy - scene.camera_pos.xy);
    alpha *= 1.0 - smoothstep(6.0, 10.0, dist);

    return float4(color, alpha);
}
"""

# --- Skybox Shaders (Fullscreen Vertical Gradient) ---

comptime SKYBOX_VERTEX_MSL = """
#include <metal_stdlib>
using namespace metal;

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

// Fullscreen triangle: 3 vertices cover the entire screen
vertex VertexOut skybox_vertex(uint vid [[vertex_id]]) {
    VertexOut out;
    // Generate fullscreen triangle from vertex ID
    float2 pos = float2((vid << 1) & 2, vid & 2);
    out.position = float4(pos * 2.0 - 1.0, 0.999, 1.0);  // Near far plane
    out.uv = float2(pos.x, 1.0 - pos.y);  // UV: (0,0) bottom-left, (1,1) top-right
    return out;
}
"""

comptime SKYBOX_FRAGMENT_MSL = """
#include <metal_stdlib>
using namespace metal;

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

struct SkyboxUniforms {
    float4 top_color;     // Gradient top color (rgb + alpha)
    float4 bottom_color;  // Gradient bottom color (rgb + alpha)
    float4 mark_color;    // Starfield rgb, .w = density (0 disables)
    float4 cam_right;     // Camera right basis, .w = tan(fovy/2)
    float4 cam_up;        // Camera up basis,    .w = aspect
    float4 cam_fwd;       // Camera forward basis, .w = physically based mode:
                          // sky intensity x display gain (0 = classic)
};

""" + _PBR_DISPLAY_MSL + """
// Cheap 3D value hash. Stars must be a pure function of DIRECTION so they sit
// still in the world while the camera moves; anything seeded by screen
// position would slide across the sky and look like a camera bug.
static inline float sky_hash(float3 p) {
    p = fract(p * 0.3183099 + float3(0.71, 0.113, 0.419));
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

fragment float4 skybox_fragment(
    VertexOut in [[stage_in]],
    constant SkyboxUniforms &sky [[buffer(0)]]
) {
    // ⚠ uv.y=0 is the TOP of the screen, not the bottom. `skybox_vertex`
    // writes `uv.y = 1.0 - pos.y` while Metal NDC has y=+1 at the top, so the
    // two cancel: uv.y runs 0 at the top to 1 at the bottom. This line used to
    // read `t = in.uv.y` against a comment claiming the opposite, which put
    // rgb2 at the zenith and rgb1 at the horizon — dm_control's sky
    // (rgb1=".4 .6 .8", rgb2="0 0 0") came out black overhead and blue at the
    // horizon, the exact inverse of MuJoCo, where rgb1 is the top.
    // The physically based mode: the sky is MuJoCo's builtin gradient BY
    // DIRECTION (`mjCTexture::BuiltinCube`: a function of elevation through its
    // own curve, `rgb1` at the zenith), at the environment's intensity, through
    // the same display transform as every surface. Measured in Filament: a sky
    // texel of 1 is drawn at the image light's intensity.
    if (sky.cam_fwd.w != 0.0) {
        float2 pndc = float2(in.uv.x, 1.0 - in.uv.y) * 2.0 - 1.0;
        float3 pdir = normalize(
            sky.cam_fwd.xyz
            + sky.cam_right.xyz * (pndc.x * sky.cam_right.w * sky.cam_up.w)
            + sky.cam_up.xyz * (pndc.y * sky.cam_right.w)
        );
        float e = asin(clamp(pdir.z, -1.0, 1.0)) / 1.5707963;
        float a = clamp(0.5 * (1.0 + 1.41421356 * e / sqrt(1.0 + e * e)), 0.0, 1.0);
        float3 texel = mix(sky.bottom_color.rgb, sky.top_color.rgb, a);
        // The haze above the horizon disk's rim (the lower half is in the
        // ground's shader): from the rim, opacity 1, up to eye level, opacity
        // 0, on MuJoCo's cone. `top_color.w` is the rim's distance over the
        // eye's height (0 = no haze), `bottom_color.w` the haze ratio,
        // `mark_color` the haze's colour: it is scaled as the sky is.
        if (sky.top_color.w > 0.0 && sky.cam_fwd.w > 0.0 && pdir.z < 0.0) {
            float k = min(-pdir.z / max(length(pdir.xy), 1e-9) * sky.top_color.w, 1.0);
            float hr = sky.bottom_color.w < 0.0 ? -sky.bottom_color.w - 1.0 : sky.bottom_color.w;
            texel = mix(texel, sky.mark_color.rgb, sky.mark_color.a * k * (1.0 + hr) / (1.0 + k * hr));
        }
        return float4(pbr_display(texel, sky.cam_fwd.w, sky.bottom_color.w < 0.0), 1.0);
    }

    float t = 1.0 - in.uv.y;
    float3 color = mix(sky.bottom_color.rgb, sky.top_color.rgb, t);

    // MuJoCo's `mark="random"`: dots baked into the skybox texture, which over
    // a dark gradient is a starfield. Rebuild the world-space view ray from
    // the camera basis, then hash a coarse grid on the unit sphere so each
    // cell holds at most one star and every star stays put in the world.
    float density = sky.mark_color.w;
    if (density > 0.0) {
        float2 ndc = float2(in.uv.x, 1.0 - in.uv.y) * 2.0 - 1.0;
        float tan_h = sky.cam_right.w;
        float aspect = sky.cam_up.w;
        float3 dir = normalize(
            sky.cam_fwd.xyz
            + sky.cam_right.xyz * (ndc.x * tan_h * aspect)
            + sky.cam_up.xyz * (ndc.y * tan_h)
        );
        // 260 cells across the sphere's diameter: fine enough that stars read
        // as points, coarse enough that neighbouring pixels share a cell and
        // the dot has a body rather than aliasing to nothing.
        float3 g = dir * 260.0;
        float3 cell = floor(g);
        if (sky_hash(cell) < density) {
            float3 star = float3(sky_hash(cell + 11.3),
                                 sky_hash(cell + 27.7),
                                 sky_hash(cell + 43.1));
            float d = length((g - cell) - star);
            // Fade rather than cut, so a star does not pop as it crosses a
            // pixel boundary.
            float b = smoothstep(0.42, 0.0, d);
            float mag = 0.35 + 0.65 * sky_hash(cell + 59.9);
            color += sky.mark_color.rgb * (b * mag);
        }
    }
    return float4(color, 1.0);
}
"""

comptime TEXT_VERTEX_MSL = """
#include <metal_stdlib>
using namespace metal;

struct TextVertIn {
    float2 pos   [[attribute(0)]];
    float2 uv    [[attribute(1)]];
    float4 color [[attribute(2)]];
};

struct TextVertOut {
    float4 pos   [[position]];
    float2 uv;
    float4 color;
};

vertex TextVertOut text_vertex(
    TextVertIn in [[stage_in]],
    constant float4x4& ortho_proj [[buffer(0)]]
) {
    TextVertOut out;
    out.pos   = ortho_proj * float4(in.pos, 0.0, 1.0);
    out.uv    = in.uv;
    out.color = in.color;
    return out;
}
"""

comptime TEXT_FRAGMENT_MSL = """
#include <metal_stdlib>
using namespace metal;

struct TextVertOut {
    float4 pos   [[position]];
    float2 uv;
    float4 color;
};

fragment float4 text_fragment(
    TextVertOut in        [[stage_in]],
    texture2d<float> atlas [[texture(0)]],
    sampler samp           [[sampler(0)]]
) {
    float alpha = atlas.sample(samp, in.uv).r;
    return float4(in.color.rgb, in.color.a * alpha);
}
"""
