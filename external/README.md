# Vendored dependencies

These are copies of third-party sources, not submodules. Only the files the
build actually compiles are kept; demos, examples and the other backends are
left out.

| Library | Upstream | Version | Commit |
| --- | --- | --- | --- |
| Dear ImGui | https://github.com/ocornut/imgui | v1.92.6 WIP | `f81df82ba56d69b58adf881525f1f0ca980c3677` |
| ImPlot | https://github.com/epezent/implot | v1.2 WIP | `72de27832d1e6299bcc930ce01073d899d420392` |

Each keeps its own licence file: `imgui/LICENSE.txt` and `implot/LICENSE`, both MIT.

## Updating

Clone the upstream repository at the tag or commit you want and copy the same
files over, then record the new commit in the table above:

    imgui/   imgui.cpp imgui_draw.cpp imgui_tables.cpp imgui_widgets.cpp
             imgui.h imconfig.h imgui_internal.h imstb_*.h LICENSE.txt
             backends/imgui_impl_glfw.*  backends/imgui_impl_opengl3*.h
             backends/imgui_impl_opengl3.cpp
    implot/  implot.cpp implot_items.cpp implot.h implot_internal.h LICENSE
