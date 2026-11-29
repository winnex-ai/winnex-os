// Root build file: it declares the plugin versions once and applies nothing.
//
// `apply false` on purpose — the version lives here, the application lives in the
// module. A plugin applied at the root would configure every module with an
// Android plugin's defaults, including `:core`, which is a plain JVM library.
plugins {
    alias(libs.plugins.android.application) apply false
    alias(libs.plugins.kotlin.android) apply false
    alias(libs.plugins.kotlin.jvm) apply false
    alias(libs.plugins.kotlin.serialization) apply false
    alias(libs.plugins.compose.compiler) apply false
}
