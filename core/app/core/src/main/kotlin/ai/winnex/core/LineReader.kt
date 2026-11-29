package ai.winnex.core

/**
 * Reassembles lines from a stream that arrives in arbitrary pieces.
 *
 * WHY THIS EXISTS AT ALL
 * ----------------------
 * `Process.getInputStream().bufferedReader().readLine()` already does this, and
 * the app does not use it: `readLine` blocks a thread per read and cannot be
 * cancelled without closing the stream under it, so "Stop" would either hang or
 * lose the last events. The runner reads into a fixed buffer on a coroutine and
 * pushes the bytes through this class instead.
 *
 * The failure it prevents is real and easy to miss: stdout is a pipe, not a
 * record device. One `read` can return half a JSON object — the app then parses
 * a truncated line, calls it [EngineEvent.Malformed], and shows the user a
 * "corrupt event" for a perfectly healthy run. Measured on a long tool output:
 * the object arrived in two pieces at the 8192-byte boundary of the pipe.
 *
 * The caller must feed a *decoded* stream (a `Reader`, not raw bytes): a
 * multi-byte character split across two `read` calls is decoded correctly by the
 * reader and mangled by `String(bytes)`.
 */
class LineReader(private val maxLineChars: Int = 4 * 1024 * 1024) {

    private val pending = StringBuilder()
    private var droppedChars = 0

    /** Feeds a chunk; returns every line it completed, without the newline. */
    fun feed(chunk: CharArray, length: Int = chunk.size): List<String> {
        val lines = ArrayList<String>(1)
        var start = 0
        for (index in 0 until length) {
            if (chunk[index] == '\n') {
                pending.append(chunk, start, index - start)
                lines += takeLine()
                start = index + 1
            }
        }
        if (start < length) {
            pending.append(chunk, start, length - start)
            // A tool that prints a binary file has no newline in it. Without a
            // ceiling this buffer grows until the app is killed by the system,
            // and the kill looks like the agent crashed.
            if (pending.length > maxLineChars) {
                droppedChars += pending.length
                pending.setLength(0)
            }
        }
        return lines
    }

    fun feed(chunk: String): List<String> = feed(chunk.toCharArray())

    /**
     * The final line of a stream that did not end with a newline. The engine
     * always ends its output with one, but a killed process does not, and the
     * `result` it managed to write is worth keeping.
     */
    fun finish(): List<String> =
        if (pending.isEmpty() && droppedChars == 0) emptyList() else listOf(takeLine())

    private fun takeLine(): String {
        var line = pending.toString()
        pending.setLength(0)

        // A run that dropped a line must not present the fragment that follows
        // as if it were a line: it is the tail of something unreadable.
        if (droppedChars > 0) {
            val dropped = droppedChars
            droppedChars = 0
            return "$OVERFLOW_MARKER $dropped characters"
        }

        if (line.endsWith("\r")) line = line.substring(0, line.length - 1)
        return line
    }

    companion object {
        /** Not JSON on purpose: it reaches the UI through [EngineEvent.Malformed]. */
        const val OVERFLOW_MARKER = "line dropped: longer than the reader accepts,"
    }
}
