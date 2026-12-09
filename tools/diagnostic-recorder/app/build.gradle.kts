plugins { id("com.android.application") }
android {
    namespace = "org.localcaptions.diagnostics"
    compileSdk = 35
    defaultConfig { applicationId = "org.localcaptions.diagnostics"; minSdk = 34; targetSdk = 35; versionCode = 1; versionName = "1.0" }
    compileOptions { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
}
