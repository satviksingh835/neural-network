// Generates a loss plot (epoch vs training loss)

#pragma once
#include <vector>

// Draws the loss plot into the current ImGui frame (loss_history[i] is the loss after epoch i + 1)
void drawLossPlot(const std::vector<double>& loss_history);

// Open ImGui window and block until it closes
bool showLossPlotWindow(const std::vector<double>& loss_history);
