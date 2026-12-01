// parallaxine: geometric vision from the command line.
#include "args.hpp"
#include "core/parallel.hpp"
#include <cstdio>
#include <cstring>

namespace {
const char *kHelp =
    "parallaxine <command> [arguments] [--option value]\n"
    "\n"
    "  render     --scene room|plane|sphere --size 320x240 --eye x,y,z --target x,y,z --out a.png\n"
    "             [--seed n --noise s --samples n --blur dx,dy,dz --depth d.png --ply cloud.ply --json truth.json] [camera options]\n"
    "  render     --set stereo|sfm|pano|flow|boards --out DIR   writes a whole input set and truth.json\n"
    "  board      --cols 8 --rows 5 --out board.png\n"
    "  detect     image --kind dog|orb|harris|fast|edges|lines|mser|board --out out.svg|out.png|out.json\n"
    "  match      a b --kind dog|orb --model none|fundamental|homography --svg m.svg --json m.json\n"
    "  calibrate  board1 board2 board3 ... --cols 8 --rows 5 --cell 0.06 --lens pinhole|radtan|fisheye --json c.json\n"
    "  sfm        image1 image2 ... --ply cloud.ply --json poses.json [camera options]\n"
    "  stereo     left right --max 64 --out disparity.png [--baseline b --ply cloud.ply] [camera options]\n"
    "  flow       a b --out flow.png [--svg arrows.svg]\n"
    "  stitch     image1 image2 ... --out panorama.png [--width 800 --bands 4]\n"
    "  segment    image --mode strokes|slic|meanshift --out out.png [--marks marks.png --regions n]\n"
    "             strokes: white pixels of the marks image are foreground, black background, grey unknown\n"
    "  marker     draw --id n --out m.png | list | detect image --out out.svg|out.json\n"
    "  convert    in.(png|ppm|pgm) out.(png|ppm|pgm)\n"
    "  solve      homography|fundamental|essential|p3p|assign|maxflow|project|sgm|bundle   reads numbers from standard input\n"
    "\n"
    "camera options: --lens --f --fx --fy --cx --cy --k k1,k2,...    common: --threads 1..4 --seed n\n"
    "Exit status: 0 success, 1 nothing found or bad data, 2 usage.\n";
}

int main(int argc, char **argv) {
  using namespace cli;
  if (argc < 2 || !std::strcmp(argv[1], "--help") || !std::strcmp(argv[1], "help")) {
    std::fputs(kHelp, argc < 2 ? stderr : stdout);
    return argc < 2 ? 2 : 0;
  }
  struct { const char *name; int (*fn)(const Args &); } commands[] = {
      {"render", cmdRender}, {"board", cmdBoard},   {"detect", cmdDetect},   {"match", cmdMatch},   {"calibrate", cmdCalibrate}, {"sfm", cmdSfm},       {"stereo", cmdStereo},
      {"flow", cmdFlow},     {"stitch", cmdStitch}, {"segment", cmdSegment}, {"marker", cmdMarker}, {"convert", cmdConvert},     {"solve", cmdSolve}};
  try {
    for (auto &c : commands)
      if (!std::strcmp(argv[1], c.name)) {
        const Args a = parse(argc, argv, 2);
        threadLimit() = a.integer("threads", 4, 1, 4);
        return c.fn(a);
      }
    throw UsageError(std::string("unknown command '") + argv[1] + "'");
  } catch (const UsageError &e) {
    std::fprintf(stderr, "parallaxine: %s\n", e.what());
    return 2;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "parallaxine: %s\n", e.what());
    return 1;
  }
}
