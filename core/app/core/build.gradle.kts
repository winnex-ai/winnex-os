// :core — the engine's contract and everything that can be proved about it
// without an Android device.
//
// WHY THIS MODULE HAS NO ANDROID PLUGIN
// -------------------------------------
// The parts that break silently are the ones with no compiler checking them: a
// field renamed in the engine, a line split across two reads, a turn whose text
// arrives twice. All three are pure logic. Keeping them in a `kotlin("jvm")`
// module means `./gradlew :core:test` proves them on any machine with a JDK —
// including a machine that has no Android SDK at all, which is the machine this
// was written on.
plugins {
    alias(libs.plugins.kotlin.jvm)
    alias(libs.plugins.kotlin.serialization)
}

// Java 17 rather than a toolchain download: a toolchain that is not installed
// fails the build with "No matching toolchain", and the fix would be one more
// plugin. 17 is what AGP 8.7 requires of the app module anyway, so both modules
// target the same class files.
java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

dependencies {
    // `api`, not `implementation`: the event types carry `JsonObject` for a tool's
    // input, so a caller that draws `tool_start` needs these types on its own
    // compile classpath. `implementation` would hide them and the app module
    // would fail to compile on a type that is already in the signature.
    api(libs.kotlinx.serialization.json)
    api(libs.kotlinx.coroutines.core)

    testImplementation(libs.junit)
    testImplementation(libs.kotlinx.coroutines.test)
}

tasks.test {
    useJUnit()
    testLogging {
        // The failure message carries the whole contract mismatch; a bare
        // "FAILED" sends the reader to the source to find out which field moved.
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
        events("passed", "skipped", "failed")
    }
}
