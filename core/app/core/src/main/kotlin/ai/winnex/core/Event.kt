package ai.winnex.core

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

/**
 * One line of the engine's stream, as a type.
 *
 * THE CONTRACT, AND WHERE IT COMES FROM
 * -------------------------------------
 * The engine is a subprocess; what it says is one JSON object per line on
 * stdout, in `--output-format stream-json`. The kinds are the ones
 * `src/main.cpp` emits:
 *
 *     text_delta  {turn, text}                        one fragment of the answer
 *     text        {turn, text}                        the whole answer for a turn
 *     tool_start  {turn, tool, input}                 a tool is about to run
 *     tool_end    {turn, tool, is_error, output}      what it returned
 *     compaction  {turn, chars_before, chars_after, messages_dropped}
 *     situacao    {turn, fase, texto}                 narrated progress, in prose
 *     result      {...}                               always the last line
 *
 * A FIELD THAT IS ABSENT IS NOT AN ERROR. The engine adds fields as it grows
 * (this app was written against a binary whose `result` already carried
 * `session_id` and `duration_ms`, which an earlier one did not), so every reader
 * here defaults rather than throws: an app that crashes when the engine learns a
 * new word is an app that has to be reinstalled to talk to its own engine.
 *
 * WHAT IS NOT HERE
 * ----------------
 * [Exit]. It is emitted by this app's runner when the process ends, not by the
 * engine, because a crash *before* `result` would otherwise leave the screen
 * waiting forever. It exists in the same sealed hierarchy so a consumer can
 * handle "the run is over" and "the run said something" in one `when`.
 */
sealed interface EngineEvent {
    /** The wire name, identical to the `type` field the engine writes. */
    val kind: String

    data class TextDelta(val turn: Int, val text: String) : EngineEvent {
        override val kind get() = "text_delta"
    }

    data class Text(val turn: Int, val text: String) : EngineEvent {
        override val kind get() = "text"
    }

    data class ToolStart(val turn: Int, val tool: String, val input: JsonObject) : EngineEvent {
        override val kind get() = "tool_start"
    }

    data class ToolEnd(
        val turn: Int,
        val tool: String,
        val isError: Boolean,
        val output: String,
    ) : EngineEvent {
        override val kind get() = "tool_end"
    }

    data class Compaction(
        val turn: Int,
        val charsBefore: Long,
        val charsAfter: Long,
        val messagesDropped: Int,
    ) : EngineEvent {
        override val kind get() = "compaction"
    }

    /**
     * `situacao` on the wire. The engine names its fields in Portuguese and this
     * class does not rename them at the parsing boundary — but the identifiers
     * are English, per the project's convention, so the mapping is stated once,
     * here, instead of in every call site.
     */
    data class Status(val turn: Int, val phase: String, val text: String) : EngineEvent {
        override val kind get() = "situacao"
    }

    data class Usage(
        val inputTokens: Long = 0,
        val outputTokens: Long = 0,
        val cacheReadTokens: Long = 0,
    )

    data class Result(
        val subtype: String,
        val sessionId: String,
        val durationMs: Long,
        val text: String,
        val stopReason: String,
        val isError: Boolean,
        val numTurns: Int,
        val toolCalls: Int,
        val retries: Int,
        val costUsd: Double,
        val usage: Usage,
    ) : EngineEvent {
        override val kind get() = "result"
    }

    /**
     * A line that is not JSON. The engine writes prose to stderr in this mode, so
     * a line of prose on stdout means the contract broke — a tool wrote to the
     * wrong descriptor, or the binary on device is not the one this app was built
     * against. Surfaced instead of dropped for the same reason the Python front
     * end surfaces it: a silent break reads as "the agent gave a bad answer".
     */
    data class Malformed(val line: String) : EngineEvent {
        override val kind get() = "malformed"
    }

    /** A type this build does not know. Kept, so a contract change is visible. */
    data class Unknown(val type: String, val raw: JsonObject) : EngineEvent {
        override val kind get() = "unknown"
    }

    /** Emitted by the runner, never by the engine: the process ended. */
    data class Exit(val code: Int, val stderrTail: String) : EngineEvent {
        override val kind get() = "exit"
    }
}

/**
 * Turns one line into one event.
 *
 * A blank line returns `null`: the engine flushes a newline after every object and
 * the final one leaves a trailing empty line, which is not an event. Everything
 * else returns an event — never an exception — because a parser that throws on
 * the last line throws away the `result` before it.
 */
object EventParser {

    private val json = Json {
        // A key the engine adds later must not make the object unreadable.
        ignoreUnknownKeys = true
        isLenient = false
    }

    fun parse(line: String): EngineEvent? {
        if (line.isBlank()) return null

        val element = try {
            json.parseToJsonElement(line)
        } catch (malformed: Exception) {
            // Not JSON at all. The engine's own output leaked into stdout.
            return EngineEvent.Malformed(line)
        }

        val obj = element as? JsonObject ?: return EngineEvent.Malformed(line)
        val type = obj.string("type") ?: return EngineEvent.Malformed(line)

        return when (type) {
            "text_delta" -> EngineEvent.TextDelta(obj.int("turn"), obj.string("text").orEmpty())

            "text" -> EngineEvent.Text(obj.int("turn"), obj.string("text").orEmpty())

            "tool_start" -> EngineEvent.ToolStart(
                turn = obj.int("turn"),
                tool = obj.string("tool").orEmpty(),
                input = obj.obj("input"),
            )

            "tool_end" -> EngineEvent.ToolEnd(
                turn = obj.int("turn"),
                tool = obj.string("tool").orEmpty(),
                isError = obj.bool("is_error"),
                output = obj.string("output").orEmpty(),
            )

            "compaction" -> EngineEvent.Compaction(
                turn = obj.int("turn"),
                charsBefore = obj.long("chars_before"),
                charsAfter = obj.long("chars_after"),
                messagesDropped = obj.int("messages_dropped"),
            )

            "situacao" -> EngineEvent.Status(
                turn = obj.int("turn"),
                phase = obj.string("fase").orEmpty(),
                text = obj.string("texto").orEmpty(),
            )

            "result" -> EngineEvent.Result(
                subtype = obj.string("subtype").orEmpty(),
                sessionId = obj.string("session_id").orEmpty(),
                durationMs = obj.long("duration_ms"),
                text = obj.string("result").orEmpty(),
                stopReason = obj.string("stop_reason").orEmpty(),
                isError = obj.bool("is_error"),
                numTurns = obj.int("num_turns"),
                toolCalls = obj.int("tool_calls"),
                retries = obj.int("retries"),
                costUsd = obj.double("cost_usd"),
                usage = obj.obj("usage").toUsage(),
            )

            else -> EngineEvent.Unknown(type, obj)
        }
    }

    private fun JsonObject.toUsage(): EngineEvent.Usage {
        val usage = obj("usage")
        return EngineEvent.Usage(
            inputTokens = usage.long("input_tokens"),
            outputTokens = usage.long("output_tokens"),
            cacheReadTokens = usage.long("cache_read_input_tokens"),
        )
    }

    // The readers below are the whole reason a wrong type does not crash the UI:
    // `turn` is a number today, and if it arrived as a string tomorrow the app
    // would still draw the answer.

    private fun JsonObject.primitive(key: String): JsonPrimitive? = this[key] as? JsonPrimitive

    // JsonNull IS a JsonPrimitive, and its `content` is the four letters "null".
    // Without the check below a null field would arrive in the UI as the text
    // "null" — a string that no default would ever produce and no test would
    // guess at.
    private fun JsonObject.string(key: String): String? {
        val value = primitive(key) ?: return null
        if (value is JsonNull) return null
        return value.content
    }

    private fun JsonObject.int(key: String): Int = primitive(key)?.content?.toIntOrNull() ?: 0

    private fun JsonObject.long(key: String): Long = primitive(key)?.content?.toLongOrNull() ?: 0L

    private fun JsonObject.double(key: String): Double = primitive(key)?.content?.toDoubleOrNull() ?: 0.0

    private fun JsonObject.bool(key: String): Boolean = primitive(key)?.content?.toBooleanStrictOrNull() ?: false

    private fun JsonObject.obj(key: String): JsonObject = this[key] as? JsonObject ?: JsonObject(emptyMap())
}

/** Parses a whole transcript at once. Used when a session is reopened. */
fun parseTranscript(lines: List<String>): List<EngineEvent> = lines.mapNotNull(EventParser::parse)
