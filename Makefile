CXX      := clang++
CXXFLAGS := -std=c++17 -Wall -Wextra -O2 -MMD -MP
TARGET   := main
BUILD    := build

IMGUI    := external/imgui
IMPLOT   := external/implot
INCLUDES := -I$(IMGUI) -I$(IMGUI)/backends -I$(IMPLOT) -Iexternal

# GLFW comes from pkg-config where it is registered (Homebrew, most Linux
# distributions); the fallback is a plain -lglfw for anything else.
GLFW_CFLAGS := $(shell pkg-config --cflags glfw3 2>/dev/null)
GLFW_LIBS   := $(shell pkg-config --libs glfw3 2>/dev/null || echo -lglfw)

# OpenGL itself is named differently on each platform.
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    # GL_SILENCE_DEPRECATION: Apple deprecated OpenGL in favour of Metal, but
    # it still runs, and the warnings would otherwise bury real ones.
    CXXFLAGS += -DGL_SILENCE_DEPRECATION
    GL_LIBS  := -framework OpenGL -framework Cocoa -framework IOKit -framework CoreVideo
else ifeq ($(OS),Windows_NT)
    GL_LIBS  := -lopengl32 -lgdi32 -luser32
else
    GL_LIBS  := -lGL
endif

INCLUDES += $(GLFW_CFLAGS)
LDLIBS   := $(GLFW_LIBS) $(GL_LIBS)

SRCS     := main.cpp LossPlot.cpp LossPlotUI.cpp \
            $(IMGUI)/imgui.cpp $(IMGUI)/imgui_draw.cpp $(IMGUI)/imgui_tables.cpp $(IMGUI)/imgui_widgets.cpp \
            $(IMGUI)/backends/imgui_impl_glfw.cpp $(IMGUI)/backends/imgui_impl_opengl3.cpp \
            $(IMPLOT)/implot.cpp $(IMPLOT)/implot_items.cpp
# Objects live under build/ rather than beside their sources: imgui and implot
# are submodules, so writing into their trees would leave them dirty.
OBJS     := $(addprefix $(BUILD)/,$(SRCS:.cpp=.o))
DEPS     := $(OBJS:.o=.d)

# bench only needs the headers, so it links neither GLFW nor OpenGL.
BENCH      := bench
BENCH_SRCS := bench.cpp
BENCH_OBJS := $(addprefix $(BUILD)/,$(BENCH_SRCS:.cpp=.o))
DEPS       += $(BENCH_OBJS:.o=.d)

# digits reads images and draws the same loss plot main does, so it needs stb
# as well as imgui and implot. Their objects are shared with $(TARGET) through
# build/, so building both costs no extra compilation.
DIGITS      := digits
DIGITS_SRCS := digits.cpp Image.cpp stb_image_impl.cpp LossPlot.cpp LossPlotUI.cpp \
               $(IMGUI)/imgui.cpp $(IMGUI)/imgui_draw.cpp $(IMGUI)/imgui_tables.cpp $(IMGUI)/imgui_widgets.cpp \
               $(IMGUI)/backends/imgui_impl_glfw.cpp $(IMGUI)/backends/imgui_impl_opengl3.cpp \
               $(IMPLOT)/implot.cpp $(IMPLOT)/implot_items.cpp
DIGITS_OBJS := $(addprefix $(BUILD)/,$(DIGITS_SRCS:.cpp=.o))
DEPS        += $(DIGITS_OBJS:.o=.d)

.PHONY: all run run-bench clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDLIBS)

$(BENCH): $(BENCH_OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^

$(DIGITS): $(DIGITS_OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

run: all
	./$(TARGET)

run-bench: $(BENCH)
	./$(BENCH)

clean:
	rm -rf $(BUILD) $(TARGET) $(BENCH) $(DIGITS)

-include $(DEPS)
