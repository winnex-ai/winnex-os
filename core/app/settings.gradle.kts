// The Android front end for winnex-code.
//
// WHY THE ROOT PROJECT IS NOT THE APP PROJECT
// -------------------------------------------
// The interesting code (the engine's event contract, the reducer that folds it
// into a screen) has no Android in it, and keeping it out of the Android module
// is what makes it testable on a plain JVM: `./gradlew :core:test` needs no
// device, no emulator and no SDK. The Android module then holds only what cannot
// be tested without one — the manifest, the resources and the process plumbing.

pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    // FAIL_ON_PROJECT_REPOS: a repository declared inside a module makes the
    // build resolve the same artifact from two places depending on which module
    // asked first. One list, at the root, or the build fails.
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "winnex-app"

include(":core")    // pure JVM: the engine contract, the reducer, the command line
include(":mobile")  // Android application: manifests, resources, process, UI
