# How it works

## How the smooth model is built

1. **Relief.** The normal map is integrated into the front surface; its large scale comes from the depth map, fitted to a guess (each part as deep as it is wide, from blowing up the outline) or to the reference body when the outline matches its pose.
2. **What kind of thing is it?** *Turned* objects (cup, vase, pawn) are recognised by a symmetric outline whose depth falls off as a circle in every row, and get their true round depth. *Flat-sided* ones get walls. Everything else is rounded.
3. **Back.** From the back picture, or the guess. A side picture sets the front and back limit of every row and cuts holes.
4. **Rust.** The maps become a distance field, a closed surface (marching tetrahedra), a block-parallel quadric simplification, then Sculta's guarded decimation, checks, UV unwrap and export. The pictures are baked into one texture; unseen parts take the colours around them.

Measured on 13 known models (Sculta's reference meshes and the VRoid sample; not included here) (volume overlap with the original, 1 = identical): one picture 0.49 on average (turned objects seen in full 0.98, the figure 0.75), front + side + back 0.63. Limits: one front picture cannot tell how deep a box is, that a table has four legs, or that a cup is hollow. Inner cavities are filled.

Environment: `STUDIO_OUTPUT` (other output folder), `STUDIO_PORT`. The images replaced by a new upload stay in `output/previous`.

## How the blocks are built (`blocks.py`)

**Default: normal surfaces (ECON-style).** Each image gets a normal map (Lotus-D). The front and back normal maps are integrated into depth surfaces (`surface.py`): least squares on the normal slopes, a weak pull toward the depth map fitted to metres on the body, no integration across depth jumps, and never behind the body. Every block between the front and the back surface is filled; without a back view the body's back closes the shape. Then every part is rounded across its own width (`round`, silhouette inflation in the Teddy / Monster Mash manner): each column keeps at most the thickness a round cross-section of its part would have there, so arms are tubes and the torso an ellipse instead of a slab, without the builder knowing what any part is. The side silhouette is then filled wherever no block stands behind it. With `use_body` off, nothing assumes a human: the camera frame and grid come from the silhouettes and the depth maps are fitted to an inflated guess, so animals, mascots and props work the same way. The side view only trims blocks clearly outside it. Blocks may stand off the body only as far as some view's silhouette sticks out past the body's own silhouette (plus `cloth`), so arms keep the body's round cross-section instead of becoming flat slabs, while hair and skirts keep their room. Hands are taken from the body (generated views disagree: open in one, a fist in another). Colours come from every view, as below, and so do normals: the GLB's vertex normals mix in the images' normal maps (normal mapping), so folds smaller than a block still catch the light. The sheet generator draws front, side and back together at full resolution.

**Fallback (no normal maps): silhouette voting**, as follows.

1. **One shared camera.** Every image is drawn following the reference body's depth, so the body, the pose and the orthographic camera are known. Uploaded drawings are scaled and centred onto that camera.
2. **One sheet.** "Generate" draws front, side and back side by side in one image (a character turnaround), then cuts it apart; the 3/4 views can be added one at a time. Views drawn in separate runs disagree (one gave the back view shoulder-length hair); views drawn together match.
3. **Voting.** Each view rejects the blocks outside its silhouette (`coverage` of the block's pixel area) or in front of its depth surface. The front always decides. With four or more other views, a block is removed only when two of them reject it, so one wrong view cannot cut hair away. With three views, the back silhouette is off by default.
4. **Thickness from depth.** Each depth map is relative, so it is fitted to metres against the body's own depth. Depth does not carve within `depth_free` of the body (it cannot tell hair lying on the back from the back). The layer the front image shows is protected from the other views' votes.
5. **Near the body.** Blocks further than `max_offset` from the body are removed. This keeps the gaps between the arms and the torso open.
6. **One surface.** Thin sheets get a minimum thickness. The occupancy is then smoothed in 3D (`smooth`, in blocks), so the stacked layers follow one surface instead of stepping in and out row by row.
7. **Colour.** Every view that sees a block contributes, weighted by how squarely it faces the surface; views of the right side are mirrored for the left. No seams appear where one view hands over to the next. `palette` > 0 reduces the colours with k-means.
8. **Export.** Only the exposed cube faces are written to `output/blocks.glb`, with the normals of the smoothed shape, so light falls on the cubes as on one continuous surface and the stair steps do not show as stripes from an angle.

## Review by a local vision model (`review.py`)

Optional. With Qwen4 running (`engines.py`, Basalt, Strata or llama.cpp; `QWEN_URL` / `QWEN_MODEL` for any other
OpenAI-compatible server), the "Check and correct with Qwen4" button (POST /api/review) runs a few rounds:
the model compares the design views with renders of the blocks at the same angles (front, side and back directly below the
design, then two diagonals), proposes up to three changes from a fixed menu (smoothing, coverage, minimum thickness,
clothing margin, the body, and local thickness edits: a box drawn on the front image with a depth scale), every variant is
built, and the model picks the closest. It is asked twice in reversed order and a change is taken only when both answers
agree. The model never writes geometry. Rounding is not on its menu (it kept preferring the boxy slabs). Stop the local AI before
generating images: it holds most of the VRAM.
