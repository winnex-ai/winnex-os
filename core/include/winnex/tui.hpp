// tui.hpp — the interactive interface.
//
// WHY NOT A LIBRARY
// -----------------
// ftxui and ncurses are both larger than this agent's entire binary (650 KB).
// What an agent needs from a terminal is narrow: raw input so a keystroke
// arrives without Enter, an alternate screen so the user's scrollback survives,
// a status line that updates, and correct cleanup on every exit path —
// including Ctrl-C and a crash.
//
// That is a few hundred lines of termios and ANSI, and it keeps the product's
// one real advantage: no dependency to install.
//
// WHAT IT SHOWS
// -------------
// Three regions, because that is what the user needs to see while the agent
// works: the conversation, the current activity (which tool, how long), and a
// status line with turns, cost and context use. A TUI that hides the cost is
// the reason the cost surprises people.
//
// BSL 1.1 | pay@winnex.ai
#ifndef WINNEX_TUI_HPP
#define WINNEX_TUI_HPP

#include <string>
#include <vector>

namespace winnex {

// Restores the terminal on destruction, including after a signal. Constructing
// it twice is a bug; the second construction is a no-op.
class Terminal {
public:
    Terminal();
    ~Terminal();

    Terminal(const Terminal&) = delete;
    Terminal& operator=(const Terminal&) = delete;

    bool interactive() const { return interactive_; }

    // Reads one line with a prompt, handling backspace and Ctrl-C.
    // Returns false on Ctrl-D or a closed input.
    //
    // The arrow keys do not belong to the line: they scroll the conversation.
    // They are reported through `scroll` as -1 (up, show older) or +1 (down,
    // show newer) and a zero-length line, so the caller can redraw. Reading a
    // key that changes the screen and then doing nothing is a key that looks
    // broken.
    //
    // `scroll` may be null, for a caller that does not show history.
    bool read_line(const std::string& prompt, std::string* line, int* scroll = nullptr);

    // Screen operations. All are no-ops when not interactive, so the same
    // code path works when stdin is a pipe.
    void clear();
    void move_to(int row, int column);
    void write(const std::string& text);
    void flush();

    int rows() const { return rows_; }
    int columns() const { return columns_; }

private:
    void enter();
    void restore();
    static void on_signal(int signal);

    bool interactive_ = false;
    int rows_ = 24;
    int columns_ = 80;

    // Saved termios so the terminal can be put back exactly as it was.
    void* saved_ = nullptr;
};

// What the status bar reports, in the order a user looks for it.
//
// The bar exists because the cost of an agent session is invisible until it
// arrives, and the context window is the thing that silently ends a long task.
// Showing both all the time is the difference between a tool you can reason
// about and one you hope about.
struct StatusInfo {
    std::string model;
    std::string provider;
    long long turns = 0;
    long long tool_calls = 0;
    double cost_usd = 0.0;
    long long tokens_in = 0;
    long long tokens_out = 0;
    long long tokens_cache = 0;
    //: Context used, 0..1. Negative means unknown.
    double context_used = -1.0;
    //: Where the shell runs: "host" or the container name.
    std::string environment;
    //: Whatever the session is doing right now, for the leftmost cell.
    std::string activity;
};

// The WINNEX wordmark, as the lines that draw it.
//
// Kept here and not in the .cpp so a test can assert the shape, and so a build
// with a different name does not silently keep the old logo.
const std::vector<std::string>& logo_lines();

// One rendered frame. Built separately from the terminal so it can be tested
// without a tty.
struct Frame {
    std::vector<std::string> conversation;   // wrapped lines, oldest first
    std::string activity;                    // what is running now
    std::string status;                      // turns, cost, context (plain text)
    std::string input;                       // the line being typed

    //: Placeholder shown in the input box when nothing has been typed. A prompt
    //: with no words in it says nothing about what this thing accepts.
    std::string input_hint = "ask, or describe a task";

    //: How many lines the conversation is scrolled UP from the bottom. 0 is the
    //: live view: newest at the bottom. Scrolling is what makes an answer that
    //: filled the screen readable after the next question pushed it up.
    int scroll_offset = 0;

    //: Total lines the conversation occupies, filled in by render(). The caller
    //: needs it to clamp scroll_offset — and to know whether there is anything
    //: above the current view at all.
    mutable int total_lines = 0;

    //: Rich status for the bar. When `use_status_info` is true the bar is
    //: drawn from this instead of `status`, with segments and colour.
    StatusInfo status_info;
    bool use_status_info = false;
    //: The wordmark occupies the top of the screen and STAYS: it is the frame's
    //: header, not a greeting. A logo that disappears leaves the user without
    //: the one anchor that says which program they are typing into.
    bool show_logo = true;
    //: Colour output. False when the terminal or the caller does not want it,
    //: so the same frame renders for a pipe and for a screen.
    bool colour = false;

    // Renders to exactly `height` lines of `width` columns. Truncation is by
    // character count, which is wrong for wide characters and right for
    // keeping the status line on the last row — the trade is stated because
    // it is a trade.
    std::vector<std::string> render(int width, int height) const;
};

// The status bar as one line of `width` columns, with colour when `colour`.
// Exposed because it is the part worth testing without a terminal.
std::string render_status_bar(const StatusInfo& info, int width, bool colour);

// The logo block, centred in `width`, with `colour` applied.
std::vector<std::string> render_logo(int width, bool colour);

// Wraps text to `width` columns on word boundaries, hard-splitting a word
// longer than the line rather than dropping it.
std::vector<std::string> wrap(const std::string& text, int width);

}  // namespace winnex

#endif  // WINNEX_TUI_HPP
