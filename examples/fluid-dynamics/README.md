# Fluid dynamics

The default Raylib viewer runs a D2Q9 lattice Boltzmann simulation in a
320 × 180 domain. It starts with two vortices and displays speed or density.
Drag the mouse to stir the fluid.

Run from this directory:

```sh
zig build run -Doptimize=ReleaseFast
```

Use Space to pause or resume, N to advance one step, R to reset, V to switch
fields, and A to toggle velocity arrows. Use [ and ] to adjust relaxation.

The build compiles `src/lbm-graph.zig` and passes its executable ZGIR to the
viewer. `zig build model` compiles the graph alone. Use
`zig build lbm-model -Doptimize=ReleaseFast` for the same graph as a shared
library in `zig-out/lib`.

## Experimental free surface

The free-surface graph, model, and Raylib viewer live in `src/free-surface/`.
Run the viewer with:

```sh
zig build experimental -Doptimize=ReleaseFast
```

Use `zig build experimental-build -Doptimize=ReleaseFast` to install the
viewer in `zig-out/bin` for later use.

The 320 × 180 domain contains liquid, interface, gas, and solid cells. The
initializer fills a stationary container with a free surface and solid perimeter.

- `Space`: pause or resume
- `N`: advance one step and pause
- `R`: reset the container
- `V`: switch between water and speed views
- `G`: toggle gravity
- Up / Down: increase or decrease gravity
- `A`: show or hide velocity arrows sampled across the field
- `[` / `]`: decrease or increase the BGK relaxation value, `omega`
- Left mouse drag: stir fluid in the direction of the drag

Mouse motion supplies a soft, localized force field to the graph for the next
solver step. The force is clipped naturally by the closed domain and creates no
additional solid or barrier cells.

The viewer reads the liquid fill fraction and velocity fields from model
outputs. Rendering does not alter the solver graph.

`omega` is copied into a model input each step, so changes apply without rebuilding
the graph. The controls keep it between 0.6 and 1.7. Velocity arrows use the same
output fields as the color view; arrow direction shows flow direction and arrow
length shows relative speed.
