# Changelog

## 1.2.0 – 2026-12-28

### New
- Threads: select the whole thread, or the whole screw, rod or nut. The number
  is the sides of one turn, and all the surfaces of the thread share the same
  lines.
- Pockets and other groups of fillets exported by CAD software as separate
  patches change together, with their corners.
- A round part cut by other geometry is changed as a whole, wherever the cut
  is: slanted across several rows, at both ends or up to the first row. The cut
  stays exactly where it was.
- Round surfaces no other method can read are changed from their own shape.
- An edge loop selected on a curved surface changes alone, open or going all
  around: the faces that touch it become n-gons and the loops beside it stay.
  It used to change the whole surface, which you get by selecting its faces.
  S sets how many columns there are between its two neighbours.

### Fixed and improved
- Shading is kept: the custom normals of the CAD export follow the change, so
  large flat faces beside a fillet no longer show reflections.
- A whole part selected at once opens several times faster.
- On a heavy part, several notches of the mouse wheel in a row are done at once
  when the wheel stops. The number follows in the header meanwhile.
- Nothing changes when you confirm at the part's own count.
- A part whose own count can't be built again opens without an error. Scroll or
  type to reach a count that works.
- A typed count confirmed after a width or a shape that failed gives the same
  mesh as the redo panel.
- Several surfaces selected together all get the number asked for, also when it
  is the number already shown. When one of them can't have it, nothing changes
  and the message says which one.
- A part you changed opens again on the number you gave it, in the same
  direction. A fillet made very fine used to open on the wrong direction.
  Typing the same number again changes nothing.
- Sharp corners and flat sides stay: the bevel around a box, a shaft with a
  flat, a slot or a rounded box used to be spread like a circle.
- Everything selected at once: the flat faces are kept, only the round parts
  change.
- Each new face keeps the material of the face it replaces and gets its own
  UVs. Vertex groups and other attributes are read at the right place.
- UVs stay on the surface they come from. A new face across a UV seam could go
  past the edge of its island, sometimes very far from it.
- The count shown on a part of a circle is its own, not the one of a full
  circle.
- A cylinder selected with its fillet starts with its sides. S goes to the
  fillet, and pressing S again always comes back to the first direction.
- Several holes that cross can be changed together when each can be read on its
  own. A hole's rim can be changed again after a first change.
- Screws with a slot or a recess work at lower counts and at more of them.
- A slot, a recess or a cut follows the sides of its round part: 6 sides make a
  true hexagon at every height, and the old points along the edges of the
  detail are gone. The detail keeps its width, its direction and its depth.
- Fillets of uneven width, which follow neither an axis nor a straight line,
  can be changed one at a time when they keep the UVs of the CAD export.
- Width works on more kinds of round parts, and its refusals say why.
- Fillets made of CAD patches keep their lines across. The face count follows the
  number of segments, down as well as up.
- A round part whose wall ends on a flat plate changes with it: the flat faces of
  the plate follow the new outline instead of ending in long thin triangles.
- Fewer thin triangles beside a border that has to stay.
- A fillet of two segments is counted across, not along.
- S on a part with a single direction says so instead of giving the sides again.
- Groups of surfaces that no single method can change are done one surface after
  the other, from 3 segments up. All of them get the number or nothing changes.
- A surface held on every side by the faces around it takes many more numbers.
  Its new lines can end anywhere on its edge, and nothing around it moves.
- Every change is checked before it is kept. One that would cross or fold faces,
  turn them over, pull a flat face out of shape or lose a part of the surface is
  refused and the mesh stays as it was.
- Faces that touch without being joined are refused at once: use Merge by
  Distance first.
- Objects with shape keys are refused, a change would lose the keys.
- A count that would make more than 30000 faces is refused before anything is
  done.

## 1.1.1 – 2026-12-19

### New
- Direction Line Size in the add-on's preferences: the size of the line and
  arrows drawn while you scroll.

### Fixed and improved
- A round part whose open end isn't a flat ring, like a boss whose wall stops
  on a step or is cut at an angle, is changed as a whole: the columns end on
  that edge, the vertices other faces hold stay, and the fans of triangles
  around it follow. It used to keep every vertex of that edge, leaving fans of
  thin triangles in the wall.
- A part of revolution with a UV seam along its profile keeps a column on that
  seam at every count. The columns used to turn with the count and the seam
  was lost.
- The direction line and its arrows follow only the Resolution Scale. The Line
  Width setting and the Resolution Scale were counted twice and made them up
  to 6 times too wide at Thick. They are also hidden with the Viewport
  Overlays.
- The mesh's select mode is kept. A change that had to try another way, or
  Esc, could leave the mesh without any.
- A box bevelled in two passes, its vertical edges first and then the top and
  bottom loops, goes back to a sharp box at once with a width of 0, whether
  its flat faces are selected or not. It took two steps. A new count changes
  its top and bottom fillets and keeps the straight wall between them, where
  the whole side used to be resampled as one curve.
- A selection made mostly of triangles is refused with a hint: join them into
  quads first with Triangles to Quads.
- Clearer tooltips and refusal messages.

## 1.1.0 – 2026-12-02

### New
- The direction Alt+B changes is drawn on the part while you scroll: a yellow
  line along the sides (or segments) being counted, cyan after S.
- Type the number of segments on the keyboard: applied as you type, Enter or
  click confirms, Esc goes back to the count before typing. A count that
  isn't possible keeps the last one that worked.
- Width on a round wall selected as faces (a hole's wall, a pin's side): its
  radius changes, the faces around follow. A hole cut by a boolean is cut
  again at the new radius when its border can't just slide.
- The segment count of a boolean hole is its number of sides: changing it
  cuts the hole again with that many sides.

### Fixed and improved

- A hole selected as its edge loop, with a wall (through a plate): the rebuilt
  wall could face inwards (its normals turned the wrong way).
- A hole made smaller than the faces around it lines up its new vertices with
  the lines of those faces when it can (4 sides in a square plate: clean quads,
  before they were concave). Too few sides for those lines: a clear message
  instead of "This strip is joined to the rest of the mesh", or instead of a
  hole asked with 3 sides that kept 5.
- Triangulate also cuts the concave quads a change leaves (at their inner
  corner), not only the n-gons.
- Screws with a slot or recess go under 8 sides when the part allows it (a
  slotted cover screw: 6 and 7 sides). A count that would fold faces, or that
  the part can't be read with again, is refused with a message.
- Two fillets meeting at a mitre (an L, a frame corner): Alt+B now changes the
  fillets' segments. Before it went along them and rounded the mitre off.
- A cylinder with an extra row on part of it (T-junctions from CAD) was
  refused at most counts ("Too many details"): the extra row is taken out.
- Back and forth with S: the result is now the same as the redo panel's.
  Coming back to a direction changes it again from the original (not on top of
  its own result), a direction set back to its count is left as it was, and
  Triangulate (T) applies to the whole result.
- S on a cylinder's rim loop after a triangulated change was refused with a
  message about fillets squared inward.
- Changing the width of a fillet no longer marks seams / sharp edges on the
  edges of the faces beside it (diagonals of a flat side cut into triangles
  that ended up next to the marked outline).
- UVs carried over a little faster on dense changes.
- The direction drawn on a part of revolution made coarse (3 to 6 sides) was
  missing.
- The direction drawn on a bevelled box: a line on every fillet (12 at most,
  6 before), half way along a fillet one face long (it sat in the corner).

- Fillets squared inward (Round, Shape 0) on a whole bevel can be changed
  again: count, width, shape (Keep keeps them square). Before, a new Alt+B
  was refused because their corners have no faces left.
- Fillets joined only by corners of four or more (a bevelled octahedron) are
  recognised as a bevel: every fillet and corner changes together. Before,
  they were taken for a plain grid and only a piece changed, or were refused.
- A box chamfered on all its edges (1 segment, triangle corners) is changed
  as a whole bevel. Before, nothing changed (a cube was taken for a part of
  revolution) or each chamfer changed on its own. In Keep the chamfers round
  like Blender's Bevel, and now the corners round with them (they stayed flat
  and stood out).
- A single fillet made very narrow (Width) can be changed again: the square
  faces at its ends were taken for round caps ("isn't round enough to be
  treated as a cylinder").
- S on a line of edges cut into 3 columns: the new line stayed bent at one end
  (snapped to a far vertex of the side), and a new Alt+B on it no longer saw a
  line. The new lines are now straight copies of the old one.
- A whole bevelled box selected with its flat faces is changed as a bevel: the
  flat faces are left out and stay as they are. Before, the closed box was
  taken for a part of revolution and became a cylinder.
- Vertex groups, color attributes and other attributes now carry over to the
  new vertices, faces and corners (they took the old ones' values only for
  UVs, seams, sharp edges, weights, materials and smooth shading): new
  vertices no longer leave their groups, new corners no longer go black.
- When Facetor can't read a selection, the message says what to select (only
  the curved faces of one round part, or a hole's edge loop; or that flat
  faces were selected with it), the technical reason after it.

## 1.0.2 – 2026-11-27

Fixes: more kinds of parts are handled, and cleaner results around them.

- A ring held by a band of triangles towards a wider loop (the foot of a flared
  boss on a cylinder top): the triangles are now cut again evenly around the
  new ring, whatever the count. Fewer sides welded vertices together and gave
  uneven, thin triangles; more sides mixed quads into the band.
- A ring held by fans from a few far-off vertices can now go below its number
  of held vertices (they are welded into the kept ones); a count so low that
  the faces around would fold over is refused with a message.
- Lines of edges without faces (a profile drawn for a Spin) work like rounded
  corners on an outline: a single straight edge between two others becomes a
  Bevel-like round with more segments, and Keep / Round / Shape / width apply.
- Slotted screw heads whose slot walls are triangulated (walls touching the
  dome at a single vertex) were refused: they are now rebuilt as parts of
  revolution with a recess (sides and profile rings).
- Domes cut by a bar: a coarse dish (rings of only a few vertices, long CAD
  triangles across them, a bar resting on it along a ring, an open rim) is now
  recognised, with every side count (odd ones too) and profile rings. The dish
  can be selected together with the bar: the bar is kept as it is.
- Fixed: UVs of unselected parts of the same object far from the change (another
  piece) were recomputed in some modes, which broke them.
- After changing the fillet of a part, the rest of the part stays selected, so
  S works on the whole part straight away.

## 1.0.1 – 2026-11-21

Fixes for boxes bevelled on all their edges (fillets meeting at corners), and
finer control.

- Width: the corners now scale around the box's real corner. Before, a wider
  bevel pushed the flat faces outwards (the box grew) and width 0 didn't give
  the exact sharp box back.
- Shape now follows Blender's Bevel scale: 1 is a square corner, 0 a square
  step inwards (it stopped short of both before). The corners follow the
  chosen shape: they were pinched as soon as it wasn't round, and very concave
  shapes failed or jumped near 0. Shape 0 makes Bevel's square steps; such a
  part can't be changed again afterwards (undo to go back).
- A second Alt+B on a box whose shape was changed rebuilt its corners with
  folds: fixed.
- Alt+B starts the shape from the part's own, so P and R don't jump back to a
  round profile.
- Shift while moving the mouse: width and shape change ten times slower.
- Faster: changing the width or the shape with the mouse no longer looks
  again for what kind of part is selected at each move (about five times
  faster on a bevelled box).

## 1.0.0 – 2026-11-17

First public release.

- Interactive segment change (Alt+B) for cylinders, tubes, tori, holes, bevels,
  fillets, parts of revolution and domes, from faces or edge loops.
- Fillet networks: boxes bevelled on all their edges and corners where several
  fillets meet are rebuilt like Blender's Bevel.
- Width (W), profile type (R: Keep / Round / Custom) and shape (P) like Blender's
  Bevel tool; width 0 gives the sharp edge back, chamfers are rounded when their
  segments go up.
- Values can be typed on the keyboard; both directions (S) are adjustable in the
  redo panel.
- Handles CAD topology: n-gon strips, ribbons, fans, T-junctions, slots and cross
  recesses, domes cut by other geometry.
- UVs and edge marks (seams, sharp, crease, bevel weight) carried over.
- Changes that would tear the mesh are refused with a message.
