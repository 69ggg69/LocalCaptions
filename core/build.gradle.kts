plugins { kotlin("jvm") }
kotlin { jvmToolchain(21); compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) } }
tasks.withType<JavaCompile>().configureEach { sourceCompatibility = "17"; targetCompatibility = "17" }
dependencies { implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.1"); testImplementation("junit:junit:4.13.2") }
