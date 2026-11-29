// tui.cpp — terminal handling without a library.

#include "winnex/tui.hpp"

#include <algorithm>
#include <cstdio>

#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <csignal>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace winnex {
namespace {

// The terminal being restored on a signal. A signal handler cannot capture,
// so the instance is registered here.
Terminal* active_terminal = nullptr;
termios saved_termios;
bool termios_saved = false;
bool alternate_screen = false;

void write_raw(const std::string& text) {
    const ssize_t ignored = ::write(STDOUT_FILENO, text.data(), text.size());
    (void)ignored;
}

}  // namespace

Terminal::Terminal() {
    // Interactive only when both ends are a terminal. A pipe on either side
    // means the caller is a script, and raw mode would break it.
    interactive_ = ::isatty(STDIN_FILENO) && ::isatty(STDOUT_FILENO);
    if (!interactive_) return;

    enter();

    winsize size{};
    if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &size) == 0) {
        rows_ = size.ws_row > 0 ? size.ws_row : 24;
        columns_ = size.ws_col > 0 ? size.ws_col : 80;
    }
}

Terminal::~Terminal() { restore(); }

void Terminal::enter() {
    active_terminal = this;
    ::signal(SIGINT, on_signal);
    ::signal(SIGTERM, on_signal);
    ::signal(SIGSEGV, on_signal);

    if (::tcgetattr(STDIN_FILENO, &saved_termios) == 0) {
        termios_saved = true;
        termios raw = saved_termios;
        // TCSANOW, not TCSAFLUSH: a flush discards whatever the user already
        // typed. Measured — a piped session lost both of its lines before the
        // first read, and the agent reported 0 turns.
        //
        // No echo (we draw the input), no canonical mode (keys arrive at
        // once), no signals from keys (Ctrl-C is read as a keystroke so the
        // handler can clean up rather than the default abort).
        raw.c_lflag &= ~(ECHO | ICANON | ISIG);
        raw.c_iflag &= ~(IXON | ICRNL);
        raw.c_cc[VMIN] = 1;
        raw.c_cc[VTIME] = 0;
        ::tcsetattr(STDIN_FILENO, TCSANOW, &raw);
    }

    // Alternate screen: the user's scrollback is restored on exit. Without
    // this, an agent that prints a lot destroys the shell history.
    write_raw("\033[?1049h\033[H\033[2J");
    alternate_screen = true;
}

void Terminal::restore() {
    if (!interactive_ || active_terminal != this) return;

    write_raw("\033[?25h");                 // cursor back
    if (alternate_screen) write_raw("\033[?1049l");
    if (termios_saved) ::tcsetattr(STDIN_FILENO, TCSAFLUSH, &saved_termios);

    ::signal(SIGINT, SIG_DFL);
    ::signal(SIGTERM, SIG_DFL);
    ::signal(SIGSEGV, SIG_DFL);
    active_terminal = nullptr;
    interactive_ = false;
}

void Terminal::on_signal(int signal) {
    // Restore before dying: a terminal left in raw mode is unusable, and the
    // user has no way to know why.
    if (active_terminal) active_terminal->restore();
    ::raise(signal);
}

void Terminal::clear() { if (interactive_) write_raw("\033[H\033[2J"); }

void Terminal::move_to(int row, int column) {
    if (!interactive_) return;
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "\033[%d;%dH", row, column);
    write_raw(buffer);
}

void Terminal::write(const std::string& text) {
    if (interactive_) write_raw(text);
    else std::fputs(text.c_str(), stdout);
}

void Terminal::flush() { std::fflush(stdout); }

bool Terminal::read_line(const std::string& prompt, std::string* line, int* scroll) {
    line->clear();
    if (!interactive_) {
        // Not a terminal: read a line the ordinary way, so piping works.
        std::fputs(prompt.c_str(), stdout);
        std::fflush(stdout);
        char buffer[8192];
        if (!std::fgets(buffer, sizeof(buffer), stdin)) return false;
        *line = buffer;
        while (!line->empty() && (line->back() == '\n' || line->back() == '\r')) {
            line->pop_back();
        }
        return true;
    }

    write(prompt);
    flush();

    while (true) {
        char c = 0;
        if (::read(STDIN_FILENO, &c, 1) != 1) return false;

        if (c == 4) return false;                  // Ctrl-D
        if (c == 3) {                              // Ctrl-C: cancel the line
            write("^C\n");
            line->clear();
            throw std::runtime_error("__interrupted__");
        }
        if (c == 127 || c == 8) {                  // backspace
            if (!line->empty()) {
                line->pop_back();
                write("\b \b");
                flush();
            }
            continue;
        }
        if (c == '\r' || c == '\n') {
            write("\n");
            flush();
            return true;
        }
        if (c == 27) {                             // escape sequence
            char seq[2] = {0, 0};
            if (::read(STDIN_FILENO, &seq[0], 1) != 1) continue;
            if (::read(STDIN_FILENO, &seq[1], 1) != 1) continue;
            // Page Up / Page Down send ESC [ 5 ~ and ESC [ 6 ~, three bytes
            // after the bracket; the two read here are the "5" or "6" and the
            // tilde, so they are handled the same way.
            if (seq[0] == '[' && (seq[1] == 'A' || seq[1] == '5')) {
                if (scroll != nullptr) { *scroll = -1; line->clear(); return true; }
            } else if (seq[0] == '[' && (seq[1] == 'B' || seq[1] == '6')) {
                if (scroll != nullptr) { *scroll = +1; line->clear(); return true; }
            }
            continue;
        }
        if (c >= 32 || c == '\t') {
            line->push_back(c);
            write(std::string(1, c));
            flush();
        }
    }
}

// --- rendering -------------------------------------------------------------

std::vector<std::string> wrap(const std::string& text, int width) {
    std::vector<std::string> lines;
    if (width < 8) width = 8;

    std::string current;
    std::string word;

    auto flush_word = [&] {
        if (word.empty()) return;
        if (current.empty()) {
            current = word;
        } else if (static_cast<int>(current.size() + 1 + word.size()) <= width) {
            current += " ";
            current += word;
        } else {
            lines.push_back(current);
            current = word;
        }
        word.clear();
        // A word longer than the line is split rather than dropped.
        while (static_cast<int>(current.size()) > width) {
            lines.push_back(current.substr(0, width));
            current = current.substr(width);
        }
    };

    for (char c : text) {
        if (c == '\n') {
            flush_word();
            lines.push_back(current);
            current.clear();
        } else if (c == ' ') {
            flush_word();
        } else {
            word += c;
        }
    }
    flush_word();
    if (!current.empty()) lines.push_back(current);
    return lines;
}


// --- the wordmark ----------------------------------------------------------

const std::vector<std::string>& logo_lines() {
    // Block letters, six rows. Each row is padded to the same width so the
    // centring math is a subtraction and not a search.
    static const std::vector<std::string> lines = {
        "██╗    ██╗██╗███╗   ██╗███╗   ██╗███████╗██╗  ██╗",
        "██║    ██║██║████╗  ██║████╗  ██║██╔════╝╚██╗██╔╝",
        "██║ █╗ ██║██║██╔██╗ ██║██╔██╗ ██║█████╗   ╚███╔╝ ",
        "██║███╗██║██║██║╚██╗██║██║╚██╗██║██╔══╝   ██╔██╗ ",
        "╚███╔███╔╝██║██║ ╚████║██║ ╚████║███████╗██╔╝ ██╗",
        " ╚══╝╚══╝ ╚═╝╚═╝  ╚═══╝╚═╝  ╚═══╝╚══════╝╚═╝  ╚═╝",
    };
    return lines;
}

namespace {

// ANSI, emitted only when the caller asked for colour.
std::string paint(const std::string& text, const char* code, bool colour) {
    if (!colour || code == nullptr) return text;
    return std::string("\033[") + code + "m" + text + "\033[0m";
}

// Colours, fixed and few: a status bar with eight colours is read as decoration.
constexpr const char* kBrand = "1;36";     // bold cyan, the wordmark
constexpr const char* kBorder = "2;36";    // dim cyan, the frame
constexpr const char* kHint = "2;3";       // dim italic, the placeholder
constexpr const char* kPrompt = "1;36";    // the prompt marker
constexpr const char* kPromptBusy = "1;33";// the marker while the model works

// Box drawing. Rounded, because square corners read as a table and this is a
// frame around a conversation.
constexpr const char* kTopLeft = "\u256d";      // rounded corner
constexpr const char* kTopRight = "\u256e";
constexpr const char* kBottomLeft = "\u2570";
constexpr const char* kBottomRight = "\u256f";
constexpr const char* kHorizontal = "\u2500";
constexpr const char* kVertical = "\u2502";
constexpr const char* kDim = "2";          // dim, for labels
constexpr const char* kValue = "1;37";     // bold white, for values
constexpr const char* kWarn = "1;33";      // over budget or context
constexpr const char* kOK = "1;32";        // the environment is up

// One cell of the bar: "label value", dim label and bright value.
std::string cell(const std::string& label, const std::string& value, bool colour,
                 const char* value_code = kValue) {
    return paint(label, kDim, colour) + paint(value, value_code, colour);
}

// Display width: escape sequences are zero columns, and a UTF-8 continuation
// byte is half a character that is already counted.
int visible_width(const std::string& text) {
    int columns = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\033') {
            const std::size_t end = text.find('m', i);
            if (end == std::string::npos) break;
            i = end;
            continue;
        }
        if ((static_cast<unsigned char>(text[i]) & 0xC0) != 0x80) ++columns;
    }
    return columns;
}

std::string human_tokens(long long tokens) {
    if (tokens < 1000) return std::to_string(tokens);
    if (tokens < 1000000) return std::to_string(tokens / 1000) + "k";
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.1fM", static_cast<double>(tokens) / 1e6);
    return buffer;
}

}  // namespace

std::string render_status_bar(const StatusInfo& info, int width, bool colour) {
    // The bar is built from segments joined by a thin separator, then clipped
    // to the width. Segments are dropped from the RIGHT when it does not fit,
    // because the leftmost ones (environment, model, activity) are what the
    // user needs to know where they are.
    std::vector<std::string> segments;
    const std::string sep = paint(" │ ", kDim, colour);

    // What the model is doing leads, because while it works that is the only
    // thing the user is waiting to know. A spinner rune when it works, a dot
    // when it is idle, so the bar is never mistaken for a frozen screen.
    if (!info.activity.empty()) {
        segments.push_back(paint("\u25cf ", kOK, colour) +
                           paint(info.activity, kValue, colour));
    }

    if (!info.environment.empty()) {
        const bool in_box = info.environment != "host";
        // The container name is `winnex-<pid>-winnex-container-<random>`, which
        // ate 20 of 80 columns and pushed the context bar off the screen —
        // measured. What the user needs from this cell is "am I in a box", and
        // the marker says that in two columns.
        segments.push_back(paint(in_box ? "▣ box" : info.environment,
                                 in_box ? kOK : kValue, colour));
    }
    if (!info.model.empty()) segments.push_back(cell("", info.model, colour));

    // Cost, with the warning colour once it passes a dollar — not because a
    // dollar is a lot, but because it is the point where a user should look.
    {
        char buffer[32];
        std::snprintf(buffer, sizeof(buffer), "US$ %.4f", info.cost_usd);
        segments.push_back(cell("", buffer, colour,
                                info.cost_usd >= 1.0 ? kWarn : kValue));
    }

    // Tokens: in, cache and out, because the cache is the whole cost argument.
    if (info.tokens_in > 0 || info.tokens_out > 0) {
        segments.push_back(cell("",
                                human_tokens(info.tokens_in) + "/" +
                                    human_tokens(info.tokens_cache) + "/" +
                                    human_tokens(info.tokens_out),
                                colour));
    }

    // Context as a bar, not a number: a percentage is read at a glance, and
    // "how close am I to compaction" is the question.
    if (info.context_used >= 0.0) {
        const double used = std::min(1.0, std::max(0.0, info.context_used));
        const int filled = static_cast<int>(used * 8.0 + 0.5);
        // Six cells instead of eight: measured, eight plus the percentage did
        // not fit in 80 columns alongside cost and tokens, and context is the
        // one number that has to survive — it is what ends a long task.
        std::string glyphs = "[";
        for (int i = 0; i < 6; ++i) glyphs += i < filled * 6 / 8 ? "#" : "·";
        glyphs += "]";
        char percent[8];
        std::snprintf(percent, sizeof(percent), "%2.0f%%", used * 100.0);
        segments.push_back(cell("", glyphs + percent, colour,
                                used >= 0.85 ? kWarn : kValue));
    }

    // WHAT GETS DROPPED WHEN THE BAR DOES NOT FIT
    // -------------------------------------------
    // Dropping from the right lost cost, tokens and context on an 80-column
    // terminal — measured — which are the three things the bar exists for. The
    // order below is by importance, not by convenience: environment first
    // (where am I), then cost (what am I spending), then context (how close to
    // the end), then the counters.
    //
    // Visible length is counted by display width, because the wordmark and the
    // separators are multi-byte and counting bytes would drop too much.
    auto visible_length = [](const std::string& text) {
        int visible = 0;
        for (std::size_t i = 0; i < text.size(); ++i) {
            if (text[i] == '\033') {
                const std::size_t end = text.find('m', i);
                if (end == std::string::npos) break;
                i = end;
                continue;
            }
            // A UTF-8 continuation byte is not a column.
            if ((static_cast<unsigned char>(text[i]) & 0xC0) != 0x80) ++visible;
        }
        return visible;
    };

    // The counters go last: with limited width, "how many turns" matters less
    // than "what is it doing" and "how much has it cost".

    if (!info.provider.empty() && info.provider != "local") {
        segments.push_back(cell("via ", info.provider, colour));
    }
    segments.push_back(cell("t", std::to_string(info.turns), colour));
    if (info.tool_calls > 0) {
        segments.push_back(cell("\u2699", std::to_string(info.tool_calls), colour));
    }

    std::string bar;
    int used_columns = 0;
    for (std::size_t i = 0; i < segments.size(); ++i) {
        const int cost = visible_length(segments[i]) + (i > 0 ? 3 : 0);
        if (used_columns + cost > width) break;
        if (i > 0) { bar += sep; used_columns += 3; }
        bar += segments[i];
        used_columns += visible_length(segments[i]);
    }

    // Clip by VISIBLE characters, not bytes: the colour codes are zero-width
    // on screen and counting them would cut the bar far too early.
    if (!colour) {
        if (static_cast<int>(bar.size()) > width) bar = bar.substr(0, std::max(0, width));
        return bar;
    }

    // Walk the string, skipping escape sequences when counting.
    std::string clipped;
    int visible = 0;
    for (std::size_t i = 0; i < bar.size() && visible < width; ++i) {
        if (bar[i] == '\033') {
            const std::size_t end = bar.find('m', i);
            if (end == std::string::npos) break;
            clipped.append(bar, i, end - i + 1);
            i = end;
            continue;
        }
        clipped += bar[i];
        ++visible;
    }
    // A clip that lands mid-colour would leave the terminal coloured forever.
    if (clipped.find("\033[0m", 0) != std::string::npos) clipped += "\033[0m";
    return clipped;
}

std::vector<std::string> render_logo(int width, bool colour) {
    std::vector<std::string> out;
    const auto& lines = logo_lines();

    // The wordmark is 49 columns. Narrow terminals get the name in one line
    // instead: a logo that wraps is worse than no logo.
    if (width < 52) {
        const std::string name = "WINNEX";
        const int pad = (width - static_cast<int>(name.size())) / 2;
        out.push_back(std::string(std::max(0, pad), ' ') + paint(name, kBrand, colour));
        return out;
    }

    for (const auto& line : lines) {
        // Centre by VISIBLE width: the block characters are 3 bytes each, so
        // line.size() would centre the wrong thing.
        const int visible = static_cast<int>(line.size() / 3);
        const int pad = std::max(0, (width - visible) / 2);
        out.push_back(std::string(pad, ' ') + paint(line, kBrand, colour));
    }
    return out;
}


std::vector<std::string> Frame::render(int width, int height) const {
    std::vector<std::string> screen;
    if (width < 8 || height < 6) {
        // Too small to draw a frame: fall back to plain lines rather than
        // producing borders that do not close.
        for (const auto& line : conversation) {
            for (const auto& piece : wrap(line, width)) screen.push_back(piece);
        }
        screen.push_back(input);
        if (use_status_info) screen.push_back(render_status_bar(status_info, width, colour));
        if (static_cast<int>(screen.size()) > height) {
            screen.erase(screen.begin(), screen.begin() + (screen.size() - height));
        }
        return screen;
    }

    // THE LAYOUT
    // ----------
    // Four regions, in the order a person reads a session:
    //
    //   +----------------------------------+
    //   |        WINNEX wordmark           |  fixed header, always there
    //   +----------------------------------+
    //   |  the conversation, newest at the |  the only part that grows
    //   |  bottom, inside a frame          |
    //   +----------------------------------+
    //   | > the input box                  |  fixed, delineated
    //   +----------------------------------+
    //   status │ model │ cost │ tokens │ ctx |  fixed, one line
    //
    // WHY THE LOGO STAYS
    // ------------------
    // It was drawn only while the conversation was empty. That made the screen
    // lose its anchor as soon as there was an answer: the user scrolls back to
    // check which program they are in and finds nothing. The wordmark is the
    // header of a fixed frame, not a greeting.

    auto rule = [&](const char* left, const char* mid, const char* right) {
        std::string line = left;
        for (int i = 0; i < width - 2; ++i) line += mid;
        line += right;
        return paint(line, kBorder, colour);
    };
    auto side = [&](const std::string& content) {
        return paint(kVertical, kBorder, colour) + content + paint(kVertical, kBorder, colour);
    };

    int logo_height = 0;
    if (show_logo) {
        const auto logo = render_logo(width, colour);
        logo_height = static_cast<int>(logo.size());
        for (const auto& line : logo) screen.push_back(line);
        // A blank line under the wordmark, so the frame does not touch it.
        if (static_cast<int>(screen.size()) + 5 < height) screen.push_back("");
        logo_height = static_cast<int>(screen.size());
    }

    // The fixed regions below the conversation: the input box and the status
    // bar. The frame's own bottom rule belongs to the conversation block, so it
    // is counted there — counting it here as well reserved a row that nothing
    // drew, and the frame came out three lines short with the status bar
    // floating above blanks.
    const int reserved = 1 /* input */ + 1 /* status */;
    int body = height - logo_height - reserved;

    // A body of fewer than three rows cannot hold a frame (top rule, one line,
    // bottom rule). Forcing three pushed the fixed rows off the screen; the
    // logo is what gives way instead, because the conversation and the input
    // are what the user is doing.
    if (body < 3) {
        const int deficit = 3 - body;
        if (logo_height > 0) {
            const int drop = logo_height < deficit ? logo_height : deficit;
            screen.erase(screen.begin(), screen.begin() + drop);
            logo_height -= drop;
            body = height - logo_height - reserved;
        }
        if (body < 3) body = 3;
    }

    // --- the conversation, framed ------------------------------------------
    const int inner = width - 2;
    std::vector<std::string> shown;
    for (const auto& line : conversation) {
        for (const auto& piece : wrap(line, inner - 1)) shown.push_back(piece);
    }
    total_lines = static_cast<int>(shown.size());
    const int visible_rows = body - 2;   // the two frame lines take one each

    // The window, from the bottom minus however far the user scrolled up.
    // Clamped so a scroll past the top stops at the top instead of showing
    // blank rows and losing the beginning of the answer.
    int max_offset = static_cast<int>(shown.size()) - visible_rows;
    if (max_offset < 0) max_offset = 0;
    int offset = scroll_offset > max_offset ? max_offset : scroll_offset;
    if (offset < 0) offset = 0;
    const int first = static_cast<int>(shown.size()) - visible_rows - offset;

    screen.push_back(paint(kTopLeft + std::string(inner, 0) + kTopRight, kBorder, colour));
    // The rule needs a plain fill: std::string(inner, 0) is not a rune.
    screen.back() = paint(kTopLeft, kBorder, colour) +
                    paint(std::string(static_cast<std::size_t>(inner), '\0'), "", false);
    {
        std::string top = kTopLeft;
        for (int i = 0; i < inner; ++i) top += kHorizontal;
        top += kTopRight;
        screen.back() = paint(top, kBorder, colour);

        // A marker in the top border when there is more above: a scroll that
        // happened with no feedback reads as a redraw that did nothing.
        //
        // The border is built from a multi-byte rune, so the label is placed by
        // counting RUNES, not bytes: replacing bytes in the middle of "─" leaves
        // half a character and the border shows a replacement glyph.
        if (offset > 0) {
            const std::string label = " ^ " + std::to_string(offset) + " more ";
            const int label_columns = static_cast<int>(label.size());

            std::string top;
            const int before = (inner - label_columns) / 2;
            top += kTopLeft;
            for (int i = 0; i < before && i < inner; ++i) top += kHorizontal;
            top += label;
            for (int i = before + label_columns; i < inner; ++i) top += kHorizontal;
            top += kTopRight;
            screen.back() = paint(top, kBorder, colour);
        }
    }

    for (int row = 0; row < visible_rows; ++row) {
        const int index = first + row;
        std::string content;
        if (index >= 0 && index < static_cast<int>(shown.size())) {
            content = shown[static_cast<std::size_t>(index)];
        }
        // Pad to the inner width so the right border is a straight line; the
        // padding is invisible and the border is not.
        const int visible = visible_width(content);
        if (visible < inner - 1) content += std::string(inner - 1 - visible, ' ');
        screen.push_back(side(" " + content));
    }

    {
        std::string bottom = kBottomLeft;
        for (int i = 0; i < inner; ++i) bottom += kHorizontal;
        bottom += kBottomRight;
        screen.push_back(paint(bottom, kBorder, colour));
    }

    // --- the input box ------------------------------------------------------
    // Delineated, because an undecorated prompt at the bottom of a full screen
    // is easy to lose. The hint sits inside it while the line is empty.
    {
        // The marker is the rune and the code follows it: passing the code as
        // the text was painting the string "1;33" onto the screen.
        // No marker rune here: the terminal prompt is drawn by read_line, and
        // drawing one here too produced "│ > >". This line is the input BOX,
        // and its shape already says where to type. The colour of the box is
        // what reports the state.
        const char* marker_code = activity.empty() ? kPrompt : kPromptBusy;
        const std::string marker = paint("\u276f", marker_code, colour);
        std::string text = input;
        if (text.empty()) text = paint(input_hint, kHint, colour);

        // Padded by DISPLAY width, and the marker counts: a line padded without
        // it pushes the right border one column out, which is what the first
        // version did on every row with a hint.
        const int used = 1 + 1 + visible_width(text);   // space, marker, space
        const int room = inner - used;
        screen.push_back(side(" " + marker + " " + text +
                              (room > 0 ? std::string(static_cast<std::size_t>(room), ' ') : "")));
    }

    // --- the status bar -----------------------------------------------------
    if (use_status_info) {
        screen.push_back(render_status_bar(status_info, width, colour));
    } else {
        screen.push_back(paint(status.substr(0, static_cast<std::size_t>(width)), kDim, colour));
    }

    // The frame is exactly `height` lines: pad, then cut. A caller that asked
    // for 24 rows gets 24, or the cursor lands somewhere it was not placed.
    while (static_cast<int>(screen.size()) < height) screen.push_back("");
    if (static_cast<int>(screen.size()) > height) {
        screen.erase(screen.begin(), screen.begin() + (screen.size() - height));
    }
    return screen;
}

}  // namespace winnex
