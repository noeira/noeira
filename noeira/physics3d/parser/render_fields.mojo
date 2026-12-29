"""`RenderFields` — the runtime render record, phase 1a.5b.

What `ComptimeRenderData` was, built at RUNTIME from `FlatModelDef` instead of
by interpreting XML in the comptime interpreter. The renderer is its only
reader, exactly as the actuation kernels are `SpecFields`' only readers, so it
is a bundle of its own rather than a family on `fields.Model`.

⚠ THE FIELD NAMES ARE `ComptimeRenderData`'S ON PURPOSE. The thirteen render
hooks in `model_def_from_xml.mojo` open with ~95 `materialize[Self._rcd.X]()`
hoists and then index `_m_X[i]` throughout their bodies. Keeping the names
identical makes the repoint one substitution per hoist with the bodies
untouched — 95 mechanical lines instead of 142 semantic ones. The grouping is
`_rcd`'s too (parallel arrays, not `List[GeomData]`) for the same reason.

⚠ ONE DELIBERATE DEPARTURE: `tex_type` carries `flat_model`'s numbering
(TEX_SKYBOX=0 / TEX_2D=1 / TEX_CUBE=2), NOT `_rcd`'s (2d=0 / skybox=1 /
cube=3). The two disagreed and NEITHER matched MuJoCo's mjtTexture
(2d=0/cube=1/skybox=2), so `tex_type == 1` meant SKYBOX on one side and 2D on
the other. Only two call sites compare it; they were fixed to name
`TEX_SKYBOX` rather than a literal, which kills the third numbering instead of
carrying it forward.

Counts (`ngeom`, `nlight`, `ncam`, `nmat`, `nsite`) are absent because nothing
reads them — the hooks take those from `ModelDefFromXML`'s comptime dimension
parameters. `ntex`, `nmesh` and `nsten` ARE read and so are kept.
"""

from .flat_model import (
    FlatModelDef,
    TEX_SKYBOX,
    TEX_2D,
    TEX_CUBE,
)
from ..gpu.constants import WRAP_SITE

# Geom-type codes, spelled here so the size dispatch below reads like the
# comptime block it mirrors. Same numbering as `physics3d.constants`.
comptime _RF_PLANE: Int = 0
comptime _RF_SPHERE: Int = 1
comptime _RF_CAPSULE: Int = 2
comptime _RF_BOX: Int = 3
comptime _RF_CYLINDER: Int = 4
comptime _RF_ELLIPSOID: Int = 6


struct RenderFields(Copyable, Movable):
    """Per-model render data, one `List` per field. CPU only.

    Built once per renderer by `build_render_fields`, never per frame: the
    hooks that read it run inside `render_frame`.
    """

    var ntex: Int
    var geom_body_id: List[Int]
    var geom_type: List[Int]
    var geom_pos_x: List[Float64]
    var geom_pos_y: List[Float64]
    var geom_pos_z: List[Float64]
    var geom_quat_x: List[Float64]
    var geom_quat_y: List[Float64]
    var geom_quat_z: List[Float64]
    var geom_quat_w: List[Float64]
    var geom_radius: List[Float64]
    var geom_half_length: List[Float64]
    var geom_half_x: List[Float64]
    var geom_half_y: List[Float64]
    var geom_half_z: List[Float64]
    var geom_rgba_r: List[Float64]
    var geom_rgba_g: List[Float64]
    var geom_rgba_b: List[Float64]
    var geom_rgba_a: List[Float64]
    var geom_material_id: List[Int]
    var geom_hfield_id: List[Int]
    """Index into the model's `<hfield>` assets, -1 for a non-hfield geom.

    ⚠ CARRIED BECAUSE THE RENDERER CANNOT GUESS IT. A `type="hfield"` geom's
    SHAPE lives in the asset — nrow/ncol and the `size` 4-vector — not in the
    geom's own record, so a renderer holding only `geom_half_*` has no way to
    draw one. This is the same gap `cam_body` was: a field the parser resolved
    and then DROPPED at the `GeomData` -> `RenderFields` boundary.
    """
    var geom_mesh_id: List[Int]
    var geom_mesh_scale: List[Float64]
    """`<mesh scale>` per GEOM, three each — 1,1,1 for a non-mesh geom.

    ⚠ PER GEOM, NOT PER ASSET, and deliberately so. `geom_mesh_id` resolves
    against the asset table BY FILENAME, and a mirrored pair (`scale="1 1 1"`
    and `scale="1 -1 1"` on the same file, which is how a model builds a left
    part from a right one) is two assets sharing one filename — so an
    asset-indexed scale would give both geoms whichever came first. The geom
    already carries its own resolved scale; read that.
    """
    var geom_group: List[Int]
    var nmesh: Int
    var mesh_names: List[String]
    var mesh_files: List[String]
    var light_dir_x: List[Float64]
    var light_dir_y: List[Float64]
    var light_dir_z: List[Float64]
    var light_diffuse_r: List[Float64]
    var light_diffuse_g: List[Float64]
    var light_diffuse_b: List[Float64]
    var light_specular_r: List[Float64]
    var light_specular_g: List[Float64]
    var light_specular_b: List[Float64]
    var light_ambient_r: List[Float64]
    var light_ambient_g: List[Float64]
    var light_ambient_b: List[Float64]
    var light_directional: List[Bool]
    var light_type: List[Int]
    """`flat_model.LIGHT_TYPE_*` per light. Point and image lights stay in
    these lists, as in `mjModel`, and are left out where the lights are drawn."""
    var light_castshadow: List[Bool]
    var light_exponent: List[Float64]
    var light_pos_x: List[Float64]
    """`<light pos>` in the LIGHT'S BODY frame, like `cam_pos` — see
    `light_body`. MuJoCo's spot lights (`directional="false"`, the MJCF
    default) have a position, a 45-degree cone and an exponent, and a wall
    outside every cone is lit by the headlight alone. The renderer treated
    every light as directional until 2026-09-15, which is how a LIBERO arena's
    two `diffuse=".8"` spots summed to 1.6 on the table (flat white) while its
    walls went black."""
    var light_pos_y: List[Float64]
    var light_pos_z: List[Float64]
    var light_body: List[Int]
    """Body each light is attached to (`mjModel.light_bodyid`); 0 = world.
    A light on a moving body is re-posed every frame from that body's pose,
    exactly as `cam_body` is for cameras."""
    var light_cutoff: List[Float64]
    """Spot cone half-angle, DEGREES (`mjModel.light_cutoff`, default 45)."""
    var light_att_0: List[Float64]
    var light_att_1: List[Float64]
    var light_att_2: List[Float64]
    var light_intensity: List[Float64]
    """`mjModel.light_intensity`: photometric, 0 when not written. Read by a
    physically based renderer only."""
    var light_range: List[Float64]
    """`mjModel.light_range`, default 10: where a spot or point light's
    falloff ends. Read by a physically based renderer only."""
    var light_texid: List[Int]
    """`mjModel.light_texid`: the texture an image light shines with, -1 for
    none. An index into the `tex_*` lists."""
    var cam_pos_x: List[Float64]
    var cam_pos_y: List[Float64]
    var cam_pos_z: List[Float64]
    var cam_quat_x: List[Float64]
    var cam_quat_y: List[Float64]
    var cam_quat_z: List[Float64]
    var cam_quat_w: List[Float64]
    var cam_fovy: List[Float64]
    var cam_mode: List[Int]
    var cam_target_body: List[Int]
    var cam_body: List[Int]
    """Body each camera is ATTACHED to (`mjModel.cam_bodyid`); 0 = worldbody.

    ⚠ `cam_pos`/`cam_quat` above are expressed in THIS body's frame, exactly as
    MuJoCo stores them. Without this column the render path could not tell a
    world-fixed camera from a wrist camera, so every camera was drawn at its
    LOCAL pose read as a world pose — correct only for the worldbody, where the
    transform is the identity. See `mj_camlight`, which calls `mj_local2Global`
    with `cam_bodyid` for every mode before it dispatches on `cam_mode`.
    """
    var tex_type: List[Int]
    var tex_builtin: List[Int]
    var tex_rgb1_r: List[Float64]
    var tex_rgb1_g: List[Float64]
    var tex_rgb1_b: List[Float64]
    var tex_rgb2_r: List[Float64]
    var tex_rgb2_g: List[Float64]
    var tex_rgb2_b: List[Float64]
    var tex_names: List[String]
    var tex_files: List[String]
    var tex_mark: List[Int]
    var tex_markrgb_r: List[Float64]
    var tex_markrgb_g: List[Float64]
    var tex_markrgb_b: List[Float64]
    var tex_random: List[Float64]
    var tex_colorspace: List[Int]
    var tex_width: List[Int]
    """The DECLARED `<texture width=>` (0 when not written). For a builtin
    texture that is `mjModel.tex_width`; for a file it is not, since MuJoCo
    reports the image's own size there and nothing here has opened the file."""
    var tex_height: List[Int]
    """`<texture colorspace>`, `mjtColorSpace` numbering; 0 = auto (the PNG's
    `sRGB` chunk decides, in `render.png_loader.load_texture_png`)."""
    var mat_rgba_r: List[Float64]
    var mat_rgba_g: List[Float64]
    var mat_rgba_b: List[Float64]
    var mat_rgba_a: List[Float64]
    var mat_shininess: List[Float64]
    var mat_specular: List[Float64]
    var mat_reflectance: List[Float64]
    var mat_tex_id: List[Int]
    var mat_texrepeat_u: List[Float64]
    var mat_texrepeat_v: List[Float64]
    var mat_texuniform: List[Bool]
    """`<material texuniform>`: repeat per SPATIAL unit rather than per
    face. `render_gl3.c:settexture` multiplies the repeat by the geom's
    `size[0]`/`size[1]` when set. Parsed since the runtime parser existed,
    dropped at this boundary until 2026-09-15."""
    var mat_emission: List[Float64]
    var mat_metallic: List[Float64]
    """`mjModel.mat_metallic`, -1 when not written. So is `mat_roughness`."""
    var mat_roughness: List[Float64]
    var mat_tex_orm: List[Int]
    """`mjModel.mat_texid[i][mjTEXROLE_ORM]`: occlusion, roughness, metallic
    in R, G, B; -1 for none. An index into the `tex_*` lists."""
    var mat_tex_normal: List[Int]
    """`mjModel.mat_texid[i][mjTEXROLE_NORMAL]`, -1 for none."""
    var site_body_id: List[Int]
    var site_pos_x: List[Float64]
    var site_pos_y: List[Float64]
    var site_pos_z: List[Float64]
    var site_size_0: List[Float64]
    var nsten: Int
    var sten_nsite: List[Int]
    var sten_sites: List[Int]
    var sten_width: List[Float64]
    var sten_rgba_r: List[Float64]
    var sten_rgba_g: List[Float64]
    var sten_rgba_b: List[Float64]
    var vis_znear: Float64
    var vis_zfar: Float64
    """`<visual><map zfar=>` and `haze=`, `<visual><rgba haze=>`, and
    `<statistic extent=>` (-1 when the compiler computes it): what the
    physically based window's far plane and horizon are made from."""
    var vis_haze: Float64
    var vis_rgba_haze: List[Float64]
    var stat_extent_user: Float64
    var filament_ao_enabled: Bool
    """MuJoCo's `filament.ao.enabled` custom numeric (on by default)."""
    var vis_fogstart: Float64
    var vis_fogend: Float64
    var vis_shadowsize: Int
    var vis_headlight_ambient_r: Float64
    var vis_headlight_ambient_g: Float64
    var vis_headlight_ambient_b: Float64
    var vis_headlight_diffuse_r: Float64
    var vis_headlight_diffuse_g: Float64
    var vis_headlight_diffuse_b: Float64
    var vis_headlight_specular_r: Float64
    var vis_headlight_specular_g: Float64
    var vis_headlight_specular_b: Float64
    var vis_headlight_always: Bool
    """See `FlatModelDef.vis_headlight_always`."""
    var vis_headlight_active: Bool
    """See `FlatModelDef.vis_headlight_active`: ON unless the model says
    `<headlight active="0">`. `vis_has_headlight` below is only "the element
    was written", and is NOT the switch."""
    var vis_has_headlight: Bool

    var group_shown: List[Bool]
    """`mjvOption.geomgroup` — which of the six geom groups are DRAWN.

    Six flags, MuJoCo's default (`mjv_defaultOption`): 1 for groups 0-2, 0
    for 3-5. `body_geom_visible` reads them, so the renderer, the picker and
    the selection outline agree by construction.

    ⚠ NOT MODEL DATA — a VIEW setting that lives here because the predicate
    that needs it takes only `rf`. `ModelRenderer.set_group_shown` is the way
    to change it; robosuite/LIBERO hide group 0 (`render_collision_mesh=False`
    in `robosuite/environments/base.py`), and the Panda's collision meshes are
    the SAME surfaces as its visual ones, so drawing both z-fights into a
    speckle over every link."""

    # ── the model's SOURCE ────────────────────────────────────────────────
    var xml_text: String
    """The model's MJCF, verbatim. Empty when the caller did not supply it.

    ⚠ THIS IS NOT REDUNDANT WITH THE LISTS ABOVE, and it is here so the render
    hooks can stop being methods on a comptime type. Two of them read the raw
    document rather than the parse — `render_skin` walks
    `<skin file= material=>` -> `<material texture=>` -> `<texture file=>`,
    and `body_names` recovers body names the physics parse discards
    (`FlatModelDef` carries names for textures, meshes and materials, and for
    nothing else). Both used to reach `Self.xml_text()`, which only a
    `ModelDefFromXML` has, and which is exactly what a RUNTIME-loaded model
    cannot offer.

    ⚠ EMPTY IS A LEGAL VALUE and means "no skin, no body names", never a
    parse failure — a caller that has no source text still gets a complete
    renderer for everything the lists describe."""

    var asset_base_dir: String
    """Directory that `file=` attributes resolve against. Empty = cwd."""

    def __init__(out self):
        """Empty — `build_render_fields` fills it."""

        self.xml_text = String("")
        self.asset_base_dir = String("")
        self.ntex = 0
        self.geom_body_id = List[Int]()
        self.geom_type = List[Int]()
        self.geom_pos_x = List[Float64]()
        self.geom_pos_y = List[Float64]()
        self.geom_pos_z = List[Float64]()
        self.geom_quat_x = List[Float64]()
        self.geom_quat_y = List[Float64]()
        self.geom_quat_z = List[Float64]()
        self.geom_quat_w = List[Float64]()
        self.geom_radius = List[Float64]()
        self.geom_half_length = List[Float64]()
        self.geom_half_x = List[Float64]()
        self.geom_half_y = List[Float64]()
        self.geom_half_z = List[Float64]()
        self.geom_rgba_r = List[Float64]()
        self.geom_rgba_g = List[Float64]()
        self.geom_rgba_b = List[Float64]()
        self.geom_rgba_a = List[Float64]()
        self.geom_material_id = List[Int]()
        self.geom_hfield_id = List[Int]()
        self.geom_mesh_id = List[Int]()
        self.geom_mesh_scale = List[Float64]()
        self.geom_group = List[Int]()
        self.nmesh = 0
        self.mesh_names = List[String]()
        self.mesh_files = List[String]()
        self.light_dir_x = List[Float64]()
        self.light_dir_y = List[Float64]()
        self.light_dir_z = List[Float64]()
        self.light_diffuse_r = List[Float64]()
        self.light_diffuse_g = List[Float64]()
        self.light_diffuse_b = List[Float64]()
        self.light_specular_r = List[Float64]()
        self.light_specular_g = List[Float64]()
        self.light_specular_b = List[Float64]()
        self.light_ambient_r = List[Float64]()
        self.light_ambient_g = List[Float64]()
        self.light_ambient_b = List[Float64]()
        self.light_directional = List[Bool]()
        self.light_type = List[Int]()
        self.light_castshadow = List[Bool]()
        self.light_exponent = List[Float64]()
        self.light_pos_x = List[Float64]()
        self.light_pos_y = List[Float64]()
        self.light_pos_z = List[Float64]()
        self.light_body = List[Int]()
        self.light_cutoff = List[Float64]()
        self.light_att_0 = List[Float64]()
        self.light_att_1 = List[Float64]()
        self.light_att_2 = List[Float64]()
        self.light_intensity = List[Float64]()
        self.light_range = List[Float64]()
        self.light_texid = List[Int]()
        self.cam_pos_x = List[Float64]()
        self.cam_pos_y = List[Float64]()
        self.cam_pos_z = List[Float64]()
        self.cam_quat_x = List[Float64]()
        self.cam_quat_y = List[Float64]()
        self.cam_quat_z = List[Float64]()
        self.cam_quat_w = List[Float64]()
        self.cam_fovy = List[Float64]()
        self.cam_mode = List[Int]()
        self.cam_target_body = List[Int]()
        self.cam_body = List[Int]()
        self.tex_type = List[Int]()
        self.tex_builtin = List[Int]()
        self.tex_rgb1_r = List[Float64]()
        self.tex_rgb1_g = List[Float64]()
        self.tex_rgb1_b = List[Float64]()
        self.tex_rgb2_r = List[Float64]()
        self.tex_rgb2_g = List[Float64]()
        self.tex_rgb2_b = List[Float64]()
        self.tex_names = List[String]()
        self.tex_files = List[String]()
        self.tex_mark = List[Int]()
        self.tex_markrgb_r = List[Float64]()
        self.tex_markrgb_g = List[Float64]()
        self.tex_markrgb_b = List[Float64]()
        self.tex_random = List[Float64]()
        self.tex_colorspace = List[Int]()
        self.tex_width = List[Int]()
        self.tex_height = List[Int]()
        self.mat_rgba_r = List[Float64]()
        self.mat_rgba_g = List[Float64]()
        self.mat_rgba_b = List[Float64]()
        self.mat_rgba_a = List[Float64]()
        self.mat_shininess = List[Float64]()
        self.mat_specular = List[Float64]()
        self.mat_reflectance = List[Float64]()
        self.mat_tex_id = List[Int]()
        self.mat_texrepeat_u = List[Float64]()
        self.mat_texrepeat_v = List[Float64]()
        self.mat_texuniform = List[Bool]()
        self.mat_emission = List[Float64]()
        self.mat_metallic = List[Float64]()
        self.mat_roughness = List[Float64]()
        self.mat_tex_orm = List[Int]()
        self.mat_tex_normal = List[Int]()
        self.site_body_id = List[Int]()
        self.site_pos_x = List[Float64]()
        self.site_pos_y = List[Float64]()
        self.site_pos_z = List[Float64]()
        self.site_size_0 = List[Float64]()
        self.nsten = 0
        self.sten_nsite = List[Int]()
        self.sten_sites = List[Int]()
        self.sten_width = List[Float64]()
        self.sten_rgba_r = List[Float64]()
        self.sten_rgba_g = List[Float64]()
        self.sten_rgba_b = List[Float64]()
        self.vis_znear = 0.0
        self.vis_zfar = 50.0
        self.vis_haze = 0.3
        self.vis_rgba_haze = List[Float64]()
        self.stat_extent_user = -1.0
        self.filament_ao_enabled = True
        self.vis_fogstart = 0.0
        self.vis_fogend = 0.0
        self.vis_shadowsize = 0
        self.vis_headlight_ambient_r = 0.0
        self.vis_headlight_ambient_g = 0.0
        self.vis_headlight_ambient_b = 0.0
        self.vis_headlight_diffuse_r = 0.4
        self.vis_headlight_diffuse_g = 0.4
        self.vis_headlight_diffuse_b = 0.4
        self.vis_headlight_specular_r = 0.5
        self.vis_headlight_specular_g = 0.5
        self.vis_headlight_specular_b = 0.5
        self.vis_headlight_active = True
        self.vis_headlight_always = False
        self.vis_has_headlight = False
        self.group_shown = List[Bool]()
        for g in range(6):
            self.group_shown.append(g < 3)


def build_render_fields(
    fmd: FlatModelDef,
    xml_text: String = String(""),
    asset_base_dir: String = String(""),
) raises -> RenderFields:
    """`FlatModelDef` → `RenderFields`. The runtime replacement for
    `parse_xml_render_data`.

    Every family here is diffed against `_rcd` by
    `tests/physics3d/test_render_data_vs_physics.mojo` while both exist —
    that gate is what licenses this function, and it found four defects in
    the sources it copies from before this was written.

    Three mappings are not straight copies and are the only places a bug can
    hide; each is commented where it happens: the mesh-asset index, the
    spatial-tendon site chain, and the texture numbering.
    """
    var rf = RenderFields()
    rf.xml_text = xml_text
    rf.asset_base_dir = asset_base_dir

    # ── geoms ─────────────────────────────────────────────────────────────
    for i in range(len(fmd.geoms)):
        var g = fmd.geoms[i]
        rf.geom_body_id.append(g.body_id)
        rf.geom_type.append(g.geom_type)
        rf.geom_pos_x.append(g.pos_x)
        rf.geom_pos_y.append(g.pos_y)
        rf.geom_pos_z.append(g.pos_z)
        rf.geom_quat_x.append(g.quat_x)
        rf.geom_quat_y.append(g.quat_y)
        rf.geom_quat_z.append(g.quat_z)
        rf.geom_quat_w.append(g.quat_w)
        # ⚠ MAPPING 4 — AN UNUSED SIZE SLOT MUST BE ZERO, NOT `GeomData`'S 0.5.
        #
        # The per-type FILL is already identical on both sides
        # (`full_parser.mojo:1703-1730` vs `xml_parser.mojo:4790-4812`, same
        # branches, same formulas, including the box's `radius` = the diagonal
        # and the sphere's `half_{x,y,z}` = its radius). What differs is the
        # value a slot keeps when its type never writes one:
        # `ComptimeRenderData` initialises to 0.0, `GeomData.__init__` to 0.5.
        # A capsule therefore carries `half_x = 0.5` in the physics record and
        # `0.0` in the render record, and a straight copy imports the 0.5.
        #
        # ⚠ AND ONE READ IS NOT TYPE-DISPATCHED. `render_ground_geoms` scans
        # `geom_radius` over EVERY geom to size the arena
        # (`max_body_radius`, `model_def_from_xml.mojo:2523`), so a mesh or
        # plane contributing 0.5 instead of 0.0 silently resizes the ground.
        # Every other size read sits inside a `gt == ...` branch.
        #
        # So this copies only the slots the type actually uses and leaves the
        # rest at 0.0. It deliberately does NOT recompute the box diagonal:
        # `GeomData.radius` already holds it, and a second copy of a formula
        # is how the `xyaxes` conjugate survived in one parser after being
        # fixed in the other.
        var r_rad = Float64(0.0)
        var r_hl = Float64(0.0)
        var r_hx = Float64(0.0)
        var r_hy = Float64(0.0)
        var r_hz = Float64(0.0)
        if g.geom_type == _RF_SPHERE:
            r_rad = g.radius
            r_hx = g.half_x
            r_hy = g.half_y
            r_hz = g.half_z
        elif g.geom_type == _RF_CAPSULE or g.geom_type == _RF_CYLINDER:
            r_rad = g.radius
            r_hl = g.half_length
        elif g.geom_type == _RF_BOX or g.geom_type == _RF_ELLIPSOID:
            r_rad = g.radius
            r_hx = g.half_x
            r_hy = g.half_y
            r_hz = g.half_z
        elif g.geom_type == _RF_PLANE:
            r_hx = g.half_x
            r_hy = g.half_y
        else:
            # MESH and anything else: `_rcd`'s trailing `else` sets only
            # `geom_radius`, from `size[0]` when there is one.
            r_rad = g.radius
        rf.geom_radius.append(r_rad)
        rf.geom_half_length.append(r_hl)
        rf.geom_half_x.append(r_hx)
        rf.geom_half_y.append(r_hy)
        rf.geom_half_z.append(r_hz)
        rf.geom_rgba_r.append(g.rgba_r)
        rf.geom_rgba_g.append(g.rgba_g)
        rf.geom_rgba_b.append(g.rgba_b)
        rf.geom_rgba_a.append(g.rgba_a)
        rf.geom_material_id.append(g.material_id)
        rf.geom_group.append(g.group)
        # ⚠ MAPPING 1 — MESH IDENTITY IS BY FILE, NOT BY INDEX. `_rcd`'s
        # `geom_mesh_id` indexes its own asset table; `GeomData.mesh_id`
        # indexes LOADED HULL data, a different space that skips every
        # visual-only mesh (SO-ARM100 loads 8 of 18). Copying it across would
        # be copying an unrelated integer. The asset table is
        # `mesh_asset_files`, whose order the render gate proves identical to
        # `_rcd.mesh_files`, so the filename is the shared key.
        var mid = -1
        if g.mesh_filename.byte_length() > 0:
            for k in range(fmd.num_mesh_assets):
                if fmd.mesh_asset_files[k] == g.mesh_filename:
                    mid = k
                    break
        # ⚠ MAPPING 2 — HFIELD IDENTITY IS BY INDEX, UNLIKE THE MESH ABOVE.
        # `GeomData.hfield_id` already indexes the `<asset><hfield>` table by
        # the order the parser read them, which is the same table the renderer
        # reads its sizes from; there is no second space to translate between.
        rf.geom_hfield_id.append(g.hfield_id)
        rf.geom_mesh_id.append(mid)
        rf.geom_mesh_scale.append(g.mesh_scale_x)
        rf.geom_mesh_scale.append(g.mesh_scale_y)
        rf.geom_mesh_scale.append(g.mesh_scale_z)

    # ── mesh assets ───────────────────────────────────────────────────────
    rf.nmesh = fmd.num_mesh_assets
    for i in range(fmd.num_mesh_assets):
        rf.mesh_names.append(fmd.mesh_asset_names[i])
        rf.mesh_files.append(fmd.mesh_asset_files[i])

    # ── lights ────────────────────────────────────────────────────────────
    for i in range(len(fmd.lights)):
        var l = fmd.lights[i]
        rf.light_dir_x.append(l.dir_x)
        rf.light_dir_y.append(l.dir_y)
        rf.light_dir_z.append(l.dir_z)
        rf.light_diffuse_r.append(l.diffuse_r)
        rf.light_diffuse_g.append(l.diffuse_g)
        rf.light_diffuse_b.append(l.diffuse_b)
        rf.light_specular_r.append(l.specular_r)
        rf.light_specular_g.append(l.specular_g)
        rf.light_specular_b.append(l.specular_b)
        rf.light_ambient_r.append(l.ambient_r)
        rf.light_ambient_g.append(l.ambient_g)
        rf.light_ambient_b.append(l.ambient_b)
        rf.light_directional.append(l.directional)
        rf.light_type.append(l.light_type)
        rf.light_castshadow.append(l.castshadow)
        rf.light_exponent.append(l.exponent)
        rf.light_pos_x.append(l.pos_x)
        rf.light_pos_y.append(l.pos_y)
        rf.light_pos_z.append(l.pos_z)
        rf.light_body.append(l.body_id)
        rf.light_cutoff.append(l.cutoff)
        rf.light_att_0.append(l.attenuation_0)
        rf.light_att_1.append(l.attenuation_1)
        rf.light_att_2.append(l.attenuation_2)
        rf.light_intensity.append(l.intensity)
        rf.light_range.append(l.light_range)
        var ltex = -1
        if l.texture.byte_length() > 0:
            for ti in range(len(fmd.textures)):
                if fmd.textures[ti].name == l.texture:
                    ltex = ti
                    break
        rf.light_texid.append(ltex)

    # ── cameras ───────────────────────────────────────────────────────────
    for i in range(len(fmd.cameras)):
        var c = fmd.cameras[i]
        rf.cam_pos_x.append(c.pos_x)
        rf.cam_pos_y.append(c.pos_y)
        rf.cam_pos_z.append(c.pos_z)
        rf.cam_quat_x.append(c.quat_x)
        rf.cam_quat_y.append(c.quat_y)
        rf.cam_quat_z.append(c.quat_z)
        rf.cam_quat_w.append(c.quat_w)
        rf.cam_fovy.append(c.fovy)
        rf.cam_mode.append(c.mode)
        rf.cam_target_body.append(c.target_body)
        rf.cam_body.append(c.body_id)

    # ── textures ──────────────────────────────────────────────────────────
    rf.ntex = len(fmd.textures)
    for i in range(len(fmd.textures)):
        var t = fmd.textures[i]
        # ⚠ MAPPING 3 — see the module docstring. This is `flat_model`'s
        # numbering, deliberately NOT `_rcd`'s.
        rf.tex_type.append(t.tex_type)
        rf.tex_builtin.append(t.builtin)
        rf.tex_mark.append(t.mark)
        rf.tex_rgb1_r.append(t.rgb1_r)
        rf.tex_rgb1_g.append(t.rgb1_g)
        rf.tex_rgb1_b.append(t.rgb1_b)
        rf.tex_rgb2_r.append(t.rgb2_r)
        rf.tex_rgb2_g.append(t.rgb2_g)
        rf.tex_rgb2_b.append(t.rgb2_b)
        rf.tex_markrgb_r.append(t.markrgb_r)
        rf.tex_markrgb_g.append(t.markrgb_g)
        rf.tex_markrgb_b.append(t.markrgb_b)
        rf.tex_random.append(t.random)
        rf.tex_colorspace.append(t.colorspace)
        rf.tex_width.append(t.width)
        rf.tex_height.append(t.height)
        rf.tex_names.append(t.name)
        rf.tex_files.append(t.file)

    # ── materials ─────────────────────────────────────────────────────────
    for i in range(len(fmd.materials)):
        var m = fmd.materials[i]
        rf.mat_rgba_r.append(m.rgba_r)
        rf.mat_rgba_g.append(m.rgba_g)
        rf.mat_rgba_b.append(m.rgba_b)
        rf.mat_rgba_a.append(m.rgba_a)
        rf.mat_shininess.append(m.shininess)
        rf.mat_specular.append(m.specular)
        rf.mat_reflectance.append(m.reflectance)
        rf.mat_tex_id.append(m.tex_id)
        rf.mat_texrepeat_u.append(m.texrepeat_u)
        rf.mat_texrepeat_v.append(m.texrepeat_v)
        rf.mat_texuniform.append(m.texuniform)
        rf.mat_emission.append(m.emission)
        rf.mat_metallic.append(m.metallic)
        rf.mat_roughness.append(m.roughness)
        rf.mat_tex_orm.append(m.orm_tex_id)
        rf.mat_tex_normal.append(m.normal_tex_id)

    # ── sites ─────────────────────────────────────────────────────────────
    for i in range(len(fmd.sites)):
        var s = fmd.sites[i]
        rf.site_body_id.append(s.body_id)
        rf.site_pos_x.append(s.pos_x)
        rf.site_pos_y.append(s.pos_y)
        rf.site_pos_z.append(s.pos_z)
        rf.site_size_0.append(s.size_0)

    # ── spatial tendons, for DRAWING only ─────────────────────────────────
    # ⚠ MAPPING 2 — `_rcd` stores the site chain FLAT (`sten_sites` is one
    # array across all tendons, walked with a cursor and `sten_nsite[t]`),
    # while `TendonData` holds each tendon's own `site_ids`. The hooks read
    # the flat form, so it is rebuilt here rather than changed there.
    var nsten = 0
    for ti in range(len(fmd.tendons)):
        var td = fmd.tendons[ti]
        if td.kind != 1:  # spatial only
            continue
        # ⚠ SITES ONLY, AND THE WRAP GEOMS ARE DROPPED ON PURPOSE. The
        # renderer draws a chain of capsules between consecutive points; it
        # has never drawn the ARC round a wrap geom (MuJoCo does). Feeding it
        # geom ids here would index `site_xpos` with a geom id — a chain
        # through arbitrary points. Straight chords through the sites are
        # wrong by the arc's bulge and right everywhere else, which for
        # softfoot's 3.5 mm pulleys is invisible. See `render_spatial_tendons`.
        var nsite_k = 0
        for k in range(td.num_wraps):
            if td.wrap_types[k] == WRAP_SITE:
                nsite_k += 1
        rf.sten_nsite.append(nsite_k)
        for k in range(td.num_wraps):
            if td.wrap_types[k] == WRAP_SITE:
                rf.sten_sites.append(td.wrap_objs[k])
        rf.sten_width.append(td.render_width)
        rf.sten_rgba_r.append(td.rgba_r)
        rf.sten_rgba_g.append(td.rgba_g)
        rf.sten_rgba_b.append(td.rgba_b)
        nsten += 1
    rf.nsten = nsten

    # ── <visual> ──────────────────────────────────────────────────────────
    rf.vis_znear = fmd.vis_znear
    rf.vis_zfar = fmd.vis_zfar
    rf.vis_haze = fmd.vis_haze
    rf.vis_rgba_haze.append(fmd.vis_rgba_haze_r)
    rf.vis_rgba_haze.append(fmd.vis_rgba_haze_g)
    rf.vis_rgba_haze.append(fmd.vis_rgba_haze_b)
    rf.vis_rgba_haze.append(fmd.vis_rgba_haze_a)
    rf.stat_extent_user = fmd.stat_extent
    rf.filament_ao_enabled = fmd.filament_ao_enabled
    rf.vis_fogstart = fmd.vis_fogstart
    rf.vis_fogend = fmd.vis_fogend
    rf.vis_shadowsize = fmd.vis_shadowsize
    rf.vis_headlight_ambient_r = fmd.vis_headlight_ambient_r
    rf.vis_headlight_ambient_g = fmd.vis_headlight_ambient_g
    rf.vis_headlight_ambient_b = fmd.vis_headlight_ambient_b
    rf.vis_headlight_diffuse_r = fmd.vis_headlight_diffuse_r
    rf.vis_headlight_diffuse_g = fmd.vis_headlight_diffuse_g
    rf.vis_headlight_diffuse_b = fmd.vis_headlight_diffuse_b
    rf.vis_headlight_specular_r = fmd.vis_headlight_specular_r
    rf.vis_headlight_specular_g = fmd.vis_headlight_specular_g
    rf.vis_headlight_specular_b = fmd.vis_headlight_specular_b
    rf.vis_headlight_active = fmd.vis_headlight_active
    rf.vis_headlight_always = fmd.vis_headlight_always
    rf.vis_has_headlight = fmd.vis_has_headlight

    return rf^


@always_inline
def body_geom_visible(rf: RenderFields, g: Int) -> Bool:
    """Is geom `g` drawn by the body-geom pass? MuJoCo's rule, in ONE place.

    ⚠ THIS EXISTED THREE TIMES INLINE AND HAD ALREADY DRIFTED. The renderer
    (`model_def_from_xml.render_body_geoms`), the picker (`studio/pick.mojo`)
    and the selection outline (`studio/outline.mojo`) each open with the same
    three skips, and `pick.mojo`'s own comment says "IDENTICAL to
    `render_body_geoms`" — while the renderer culled `alpha < 0.99` and the
    other two culled `alpha < 1.0`, so a geom at alpha 0.995 drew and could
    not be picked. "You pick what you see" is the picker's stated contract and
    only a shared predicate can keep it.

    The three rules:

    1. PLANES belong to `render_ground_geoms`, which draws them with the
       ground's own material and extent. Not a visibility statement — a
       "some other pass owns this one".

    2. GROUP IS MuJoCo'S VISIBILITY MECHANISM. `mjv_defaultOption`
       (engine_vis_init.c) sets `geomgroup` to 1 for groups 0-2 and 0 for the
       rest, so 3+ is hidden by default. Skipping this check is what drew
       dm_control's dog as a teal skeleton: it parks its collision capsules in
       group 3 and its 162 bone meshes in group 5. The flags are
       `rf.group_shown`, so a viewer can flip one the way `mjvOption` does —
       LIBERO hides group 0, where the Panda's collision meshes coincide with
       its visual ones and z-fight into a speckle.

    3. ALPHA ZERO IS INVISIBLE, and NOTHING ELSE IS. `mjc_` renders a
       translucent geom translucent; only `rgba[3] == 0` removes it.

    ⚠⚠ RULE 3 USED TO READ `alpha < 0.99`, AND IT HID 490 GEOMS. Measured
    2026-08-26 by loading all 58 assets in MuJoCo 3.10 and asking for the
    resolved per-geom group and rgba: 11 models carry a visible-group geom
    with `0 < alpha < 0.99`, and every one of them was being dropped —
    SO-ARM100/101's REACH TARGET (the red sphere the task is scored on), dog's
    two irises, and the duplo bricks in `stack_2_bricks` / `stack_3_bricks` /
    `stack_3_random` / `reassemble5`, i.e. 64 to 160 geoms each and the object
    the whole manipulation task is ABOUT. The heuristic was reading
    "translucent" as "collision proxy", which is what GROUP already says.

    ⚠ THEY DRAW OPAQUE, THOUGH. `Renderer3D`'s solid pipeline is built with
    `enable_blend=False` (the ground pass is the only blended one), so a geom
    at alpha 0.6 is drawn at alpha 1.0 — MuJoCo would blend it. Visible and
    solid beats invisible, and that is the whole claim here; a real
    transparency pass needs its own pipeline and a back-to-front sort, and is
    not what this predicate decides.
    """
    if rf.geom_type[g] == _RF_PLANE:
        return False
    var grp = rf.geom_group[g]
    if grp < 0 or grp >= len(rf.group_shown):
        return False
    if not rf.group_shown[grp]:
        return False
    if rf.geom_rgba_a[g] <= 0.0:
        return False
    return True
