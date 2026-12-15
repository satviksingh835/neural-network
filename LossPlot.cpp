// Generates a loss plot (epoch vs training loss)

#include "LossPlot.hpp"
#include <implot.h>

using namespace std;

void drawLossPlot(const vector<double>& loss_history) {
    if (loss_history.empty()) {
        return;
    }

    if (ImPlot::BeginPlot("Training Loss")) {
        ImPlot::SetupAxes("Epoch", "Log10 Mean Squared Loss");
        ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
        ImPlot::PlotLine("Loss", loss_history.data(), static_cast<int>(loss_history.size()), 1.0, 1.0);
        ImPlot::EndPlot();
    }
}
