package org.localcaptions.ml

import android.content.Context
import java.io.File
import java.security.MessageDigest
import org.json.JSONObject

/** Models are bundled for a first launch in airplane mode, verified on installation, and never fetched silently. */
class ModelRepository(private val context: Context) {
    data class Artifact(val path: String, val size: Long, val sha256: String)
    data class Model(val id: String, val version: String, val license: String, val source: String, val artifacts: List<Artifact>)
    val models: List<Model> by lazy {
        val json = JSONObject(context.assets.open("models/catalog.json").bufferedReader().use { it.readText() })
        val entries = json.getJSONArray("models")
        List(entries.length()) { index ->
            val entry = entries.getJSONObject(index)
            val files = entry.getJSONArray("artifacts")
            Model(entry.getString("id"), entry.getString("version"), entry.getString("license"), entry.getString("source"),
                List(files.length()) { fileIndex ->
                    val file = files.getJSONObject(fileIndex)
                    Artifact(file.getString("path"), file.getLong("size"), file.getString("sha256"))
                })
        }
    }

    fun directory(id: String): File {
        require(id in setOf("tone", "campplus", "nemotron", "silero", "titanet-small", "gigaam-v4")) { "Unknown model: $id" }
        return File(context.noBackupFilesDir, "models/$id")
    }

    fun isInstalled(id: String): Boolean {
        val model = models.firstOrNull { it.id == id } ?: return false
        val dir = directory(id)
        return File(dir, ".verified").takeIf { it.isFile }?.readText() == model.version &&
            model.artifacts.all { File(dir, it.path.substringAfterLast('/')).length() == it.size }
    }

    @Synchronized
    fun installBundled(onProgress: (String) -> Unit = {}) {
        for (model in models) {
            if (isInstalled(model.id)) continue
            val dir = directory(model.id).also { check(it.isDirectory || it.mkdirs()) }
            File(dir, ".verified").delete()
            for (artifact in model.artifacts) {
                onProgress("Проверка модели ${model.id}…")
                val name = artifact.path.substringAfterLast('/')
                require(name.isNotEmpty() && name != "." && name != "..")
                val temp = File(dir, "$name.part")
                val destination = File(dir, name)
                try {
                    val digest = MessageDigest.getInstance("SHA-256")
                    var size = 0L
                    context.assets.open("models/${artifact.path}").use { input ->
                        temp.outputStream().use { output ->
                            val buffer = ByteArray(128 * 1024)
                            while (true) {
                                val count = input.read(buffer)
                                if (count < 0) break
                                output.write(buffer, 0, count); digest.update(buffer, 0, count); size += count
                            }
                            output.fd.sync()
                        }
                    }
                    val actual = digest.digest().joinToString("") { "%02x".format(it) }
                    check(size == artifact.size && actual == artifact.sha256) { "Модель ${model.id} повреждена: SHA-256 не совпадает" }
                    check(temp.renameTo(destination)) { "Не удалось установить модель ${model.id}" }
                } finally { temp.delete() }
            }
            val marker = File(dir, ".verified.part")
            marker.writeText(model.version)
            check(marker.renameTo(File(dir, ".verified")))
        }
    }

    fun verify(id: String): Boolean {
        val model = models.firstOrNull { it.id == id } ?: return false
        return model.artifacts.all { artifact ->
            val file = File(directory(id), artifact.path.substringAfterLast('/'))
            file.isFile && file.length() == artifact.size && file.inputStream().use { input ->
                val digest = MessageDigest.getInstance("SHA-256")
                val buffer = ByteArray(128 * 1024)
                while (true) { val count = input.read(buffer); if (count < 0) break; digest.update(buffer, 0, count) }
                digest.digest().joinToString("") { "%02x".format(it) } == artifact.sha256
            }
        }
    }
}
