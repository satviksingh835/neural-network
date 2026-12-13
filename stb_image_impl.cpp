// stb_image is a header that carries its own implementation. Exactly one
// translation unit must ask for it, and this is that unit.
//
// The warnings are silenced only here. stb is vendored, not ours to fix, and
// its output would otherwise bury the warnings that are worth reading.

#if defined(__clang__)
#pragma clang diagnostic ignored "-Wall"
#pragma clang diagnostic ignored "-Wextra"
#elif defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wall"
#pragma GCC diagnostic ignored "-Wextra"
#endif

#define STB_IMAGE_IMPLEMENTATION
// Only the formats the dataset and a phone camera actually produce, which
// keeps the compiled size and the decoder's attack surface down.
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#include "stb/stb_image.h"

// Writing is only used to build test sheets, and only PNG of the formats on
// offer: lossless, so a sheet reads back as it was written.
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb/stb_image_write.h"
