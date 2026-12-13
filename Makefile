CXX      := clang++
CXXFLAGS := -std=c++17 -Wall -Wextra -O2 -MMD -MP
TARGET   := main

IMGUI    := external/imgui
IMPLOT   := external/implot
INCLUDES := -I$(IMGUI) -I$(IMGUI)/backends -I$(IMPLOT)
LDLIBS   := -ld3d11 -ld3dcompiler -ldxgi -ldwmapi -lgdi32 -luser32

SRCS     := main.cpp LossPlot.cpp LossPlotUI.cpp \
            $(IMGUI)/imgui.cpp $(IMGUI)/imgui_draw.cpp $(IMGUI)/imgui_tables.cpp $(IMGUI)/imgui_widgets.cpp \
            $(IMGUI)/backends/imgui_impl_win32.cpp $(IMGUI)/backends/imgui_impl_dx11.cpp \
            $(IMPLOT)/implot.cpp $(IMPLOT)/implot_items.cpp
OBJS     := $(SRCS:.cpp=.o)

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDLIBS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

run: all
	./$(TARGET)

clean:
	rm -f $(OBJS) $(OBJS:.o=.d) $(TARGET)

-include $(OBJS:.o=.d)
