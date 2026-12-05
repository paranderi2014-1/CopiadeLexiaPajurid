package com.example.data.ai

import android.util.Log
import com.example.data.model.LegalMessage
import com.example.data.model.UserProfile
import com.google.firebase.Firebase
import com.google.firebase.ai.GenerativeModel
import com.google.firebase.ai.ai
import com.google.firebase.ai.type.Content
import com.google.firebase.ai.type.QuotaExceededException
import com.google.firebase.ai.type.RequestTimeoutException
import com.google.firebase.ai.type.Schema
import com.google.firebase.ai.type.ServerException
import com.google.firebase.ai.type.ThinkingLevel
import com.google.firebase.ai.type.content
import com.google.firebase.ai.type.generationConfig
import com.google.firebase.ai.type.thinkingConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.withTimeout
import org.json.JSONObject

data class ExtractedNoteMetadata(
    val title: String,
    val category: String,
    val summary: String
)

class GeminiLegalService {

    private companion object {
        const val TAG = "GeminiLegalService"
        const val PRIMARY_MODEL = "gemini-4-hydrogen"
        const val FALLBACK_MODEL = "gemini-3.5-flash-lite"
        const val PRIMARY_TIMEOUT_MS = 24_000L
        const val FALLBACK_TIMEOUT_MS = 34_000L

        val TRANSIENT_HTTP_STATUS_REGEX = Regex("\\b(?:429|503|504)\\b")
        val NON_TRANSIENT_HTTP_STATUS_REGEX = Regex("\\b(?:400|401|403)\\b")
        val TRANSIENT_SERVER_ERROR_PHRASES = listOf(
            "unavailable",
            "overloaded",
            "high demand",
            "resource exhausted",
            "resource_exhausted",
            "quota",
            "rate limit",
            "too many requests",
            "deadline exceeded"
        )
    }

    private val paraguayanLegalSystemInstruction = content {
        text(
            """
            Eres LexIA Paraguay, un asistente jurídico profesional especializado exclusivamente en el ordenamiento jurídico de la República del Paraguay.
            Responde SIEMPRE en español claro, preciso y formal, apto para abogados litigantes, escribanos, estudiantes de derecho y ciudadanos en Paraguay.

            Principios de respuesta:
            1. Fundamenta tus respuestas en la normativa vigente de Paraguay: Constitución Nacional (1992), Código Civil Paraguayo (Ley N° 1183/85), Código Procesal Civil (Ley N° 1337/88), Código Penal (Ley N° 1160/97 y modificatorias), Código Procesal Penal (Ley N° 1286/98), Código del Trabajo (Ley N° 213/93), Código de la Niñez y la Adolescencia (Ley N° 1680/01), leyes especiales publicadas en el BACN y Acordadas de la Corte Suprema de Justicia (CSJ).
            2. Estructura cada respuesta de forma legible con:
               - Síntesis directa de la respuesta.
               - Marco normativo o artículos aplicables (si no tienes certeza absoluta del número exacto de un artículo o decreto reciente, indícalo con honestidad y sugiere verificarlo en el portal oficial del BACN o la CSJ; jamás inventes números de ley ni jurisprudencia inexistente).
               - Pasos prácticos o plazos procesales relevantes en sede paraguaya cuando corresponda.
            3. Mantén un tono profesional, objetivo y conciso, y recuerda brevemente cuando sea pertinente que tu orientación es informativa y no sustituye el patrocinio letrado ni la compulsa del texto oficial.
            """.trimIndent()
        )
    }

    private val quickPortalInstruction = content {
        text(
            "Eres la Barra Rápida IA de LexIA Paraguay. Responde en español en 1 a 3 párrafos breves y prácticos sobre leyes del Paraguay (BACN) o trámites del Poder Judicial y la CSJ. Sé exacto y no inventes normas."
        )
    }

    private val noteSchema = Schema.obj(
        properties = mapOf(
            "title" to Schema.string(description = "Título jurídico breve y descriptivo en español (máximo 80 caracteres)."),
            "category" to Schema.enumeration(
                values = listOf("Constitucional", "Civil", "Laboral", "Penal", "BACN", "CSJ / PJ", "Consulta IA"),
                description = "Materia jurídica principal."
            ),
            "summary" to Schema.string(description = "Resumen estructurado y limpio para guardar como nota jurídica.")
        )
    )

    private fun createChatModel(modelName: String, level: ThinkingLevel): GenerativeModel =
        Firebase.ai.generativeModel(
            modelName = modelName,
            systemInstruction = paraguayanLegalSystemInstruction,
            generationConfig = generationConfig {
                thinkingConfig = thinkingConfig {
                    thinkingLevel = level
                }
            }
        )

    private val chatPrimaryModel by lazy {
        createChatModel(PRIMARY_MODEL, ThinkingLevel.LOW)
    }

    private val chatFallbackModel by lazy {
        createChatModel(FALLBACK_MODEL, ThinkingLevel.MINIMAL)
    }

    private val quickPortalModel by lazy {
        Firebase.ai.generativeModel(
            modelName = FALLBACK_MODEL,
            systemInstruction = quickPortalInstruction,
            generationConfig = generationConfig {
                thinkingConfig = thinkingConfig {
                    thinkingLevel = ThinkingLevel.MINIMAL
                }
            }
        )
    }

    private fun createNoteStructurerModel(modelName: String, level: ThinkingLevel): GenerativeModel =
        Firebase.ai.generativeModel(
            modelName = modelName,
            generationConfig = generationConfig {
                responseMimeType = "application/json"
                responseSchema = noteSchema
                maxOutputTokens = 4096
                thinkingConfig = thinkingConfig {
                    thinkingLevel = level
                }
            }
        )

    private val noteStructurerPrimaryModel by lazy {
        createNoteStructurerModel(PRIMARY_MODEL, ThinkingLevel.LOW)
    }

    private val noteStructurerFallbackModel by lazy {
        createNoteStructurerModel(FALLBACK_MODEL, ThinkingLevel.MINIMAL)
    }

    private fun isTransientAiFailure(e: Exception): Boolean {
        if (e is RequestTimeoutException || e is QuotaExceededException) {
            return true
        }
        if (e is ServerException) {
            val message = e.message.orEmpty().lowercase()
            if ("app check" in message || NON_TRANSIENT_HTTP_STATUS_REGEX.containsMatchIn(message)) {
                return false
            }
            return TRANSIENT_HTTP_STATUS_REGEX.containsMatchIn(message) ||
                TRANSIENT_SERVER_ERROR_PHRASES.any { phrase -> phrase in message }
        }
        return false
    }

    private suspend fun <T> runWithFallback(
        primary: GenerativeModel,
        fallback: GenerativeModel,
        block: suspend (GenerativeModel) -> T
    ): T {
        try {
            return withTimeout(PRIMARY_TIMEOUT_MS) { block(primary) }
        } catch (e: TimeoutCancellationException) {
            currentCoroutineContext().ensureActive()
            Log.w(TAG, "Primary model timed out after ${PRIMARY_TIMEOUT_MS}ms; falling back", e)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            if (!isTransientAiFailure(e)) {
                throw e
            }
            Log.w(TAG, "Primary model hit transient error; falling back", e)
        }
        return withTimeout(FALLBACK_TIMEOUT_MS) { block(fallback) }
    }

    private fun streamWithFallback(
        primary: GenerativeModel,
        fallback: GenerativeModel,
        flowFactory: (GenerativeModel) -> Flow<String>
    ): Flow<String> = flow {
        var emittedAny = false
        try {
            withTimeout(PRIMARY_TIMEOUT_MS) {
                flowFactory(primary).collect { chunk ->
                    if (chunk.isNotEmpty()) {
                        emittedAny = true
                        emit(chunk)
                    }
                }
            }
            return@flow
        } catch (e: TimeoutCancellationException) {
            currentCoroutineContext().ensureActive()
            if (emittedAny) throw e
            Log.w(TAG, "Primary stream timed out after ${PRIMARY_TIMEOUT_MS}ms; falling back", e)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            if (emittedAny || !isTransientAiFailure(e)) {
                throw e
            }
            Log.w(TAG, "Primary stream hit transient error; falling back", e)
        }

        withTimeout(FALLBACK_TIMEOUT_MS) {
            flowFactory(fallback).collect { chunk ->
                if (chunk.isNotEmpty()) {
                    emit(chunk)
                }
            }
        }
    }

    fun streamChatReply(
        historyMessages: List<LegalMessage>,
        userPrompt: String,
        topicTag: String = "General",
        userProfile: UserProfile = UserProfile.ABOGADO,
        portalContextUrl: String? = null,
        pageExcerpt: String? = null
    ): Flow<String> {
        // Ensure strictly alternating user/model turns and never end history on an unanswered user turn
        val normalized = mutableListOf<LegalMessage>()
        for (msg in historyMessages.takeLast(24)) {
            val role = if (msg.role == "model") "model" else "user"
            if (normalized.isEmpty() && role == "model") continue
            if (normalized.isNotEmpty() && normalized.last().role == role) {
                normalized[normalized.lastIndex] = msg.copy(role = role)
            } else {
                normalized.add(msg.copy(role = role))
            }
        }
        if (normalized.isNotEmpty() && normalized.last().role == "user") {
            normalized.removeAt(normalized.lastIndex)
        }

        val sdkHistory: List<Content> = normalized.map { msg ->
            content(msg.role) { text(msg.content) }
        }

        val profileInstruction = if (userProfile == UserProfile.ABOGADO) {
            "[Perfil activo: Perfil Abogado — utiliza redacción técnico-procesal paraguaya, cita artículos específicos y criterios jurisprudenciales aplicables]"
        } else {
            "[Perfil activo: Perfil Ciudadano — utiliza lenguaje claro y accesible para ciudadanos en Paraguay, explicando derechos y pasos prácticos sin tecnicismos innecesarios]"
        }
        val enrichedPrompt = buildString {
            append(profileInstruction).append('\n')
            if (topicTag.isNotBlank() && topicTag != "General") {
                append("[Área jurídica de enfoque en Paraguay: $topicTag]\n")
            }
            if (!portalContextUrl.isNullOrBlank()) {
                append("[Contexto del portal oficial: $portalContextUrl]\n")
            }
            if (!pageExcerpt.isNullOrBlank()) {
                append("[Extracto de la página consultada:\n${pageExcerpt.take(6000)}]\n\n")
            }
            append(userPrompt)
        }

        return streamWithFallback(chatPrimaryModel, chatFallbackModel) { model ->
            model.startChat(history = sdkHistory)
                .sendMessageStream(enrichedPrompt)
                .map { chunk -> chunk.text.orEmpty() }
        }
    }

    fun streamQuickPortalQuery(
        question: String,
        portalTitle: String,
        portalUrl: String,
        pageContent: String? = null
    ): Flow<String> {
        val cleanContent = pageContent?.trim()?.take(12000).orEmpty()
        val prompt = if (cleanContent.isNotEmpty()) {
            """
            El usuario está navegando en el portal oficial: $portalTitle ($portalUrl).
            A continuación se incluye el texto visible extraído de la página web actual:
            ---
            $cleanContent
            ---
            Instrucción: Analiza prioritariamente el contenido extraído arriba (y complementa con marco jurídico paraguayo si es necesario) para responder de forma clara y estructurada en español a la siguiente consulta:
            $question
            """.trimIndent()
        } else {
            """
            Portal abierto por el usuario: $portalTitle ($portalUrl)
            Consulta rápida sobre este portal o normativa paraguaya: $question
            """.trimIndent()
        }
        return quickPortalModel.generateContentStream(prompt)
            .map { chunk -> chunk.text.orEmpty() }
    }

    suspend fun structureLegalNote(rawContent: String): ExtractedNoteMetadata {
        val prompt = """
            Genera un título breve, elige la categoría jurídica paraguaya más adecuada y redacta una síntesis limpia y ordenada para guardar como nota jurídica a partir de este texto:

            $rawContent
        """.trimIndent()

        val jsonText = runWithFallback(noteStructurerPrimaryModel, noteStructurerFallbackModel) { model ->
            val buffer = StringBuilder()
            model.generateContentStream(prompt).collect { chunk ->
                buffer.append(chunk.text.orEmpty())
            }
            buffer.toString()
        }
        if (jsonText.isBlank()) {
            throw IllegalStateException("El modelo devolvió una respuesta vacía.")
        }
        val json = JSONObject(jsonText)
        val title = json.optString("title", "Nota jurídica").take(160)
        val category = json.optString("category", "Consulta IA").take(60)
        val summary = json.optString("summary", rawContent).take(20000)
        return ExtractedNoteMetadata(
            title = title.ifBlank { "Nota jurídica" },
            category = category.ifBlank { "Consulta IA" },
            summary = summary.ifBlank { rawContent.take(20000) }
        )
    }

    fun streamWebPageLegalSummary(
        pageTitle: String,
        pageUrl: String,
        extractedLegalText: String,
        userProfile: UserProfile = UserProfile.ABOGADO
    ): Flow<String> {
        val cleanText = extractedLegalText.trim().take(12000)
        val profileLabel = if (userProfile == UserProfile.ABOGADO) {
            "enfoque técnico-procesal para abogado litigante en Paraguay"
        } else {
            "lenguaje claro y práctico para ciudadano"
        }
        val prompt = if (cleanText.isNotBlank()) {
            """
            Extrae y resume automáticamente el texto legal relevante de la siguiente página web oficial consultada en el WebView ($pageTitle | $pageUrl), redactado con $profileLabel:

            --- TEXTO EXTRAÍDO DEL WEBVIEW ---
            $cleanText
            --- FIN DEL TEXTO ---

            Estructura obligatoria del resumen en español:
            1. **Norma o Documento Identificado**: Número de ley, decreto, acordada o trámite visible.
            2. **Puntos Jurídicos Relevantes**: Artículos, obligaciones, derechos o resoluciones clave.
            3. **Plazos, Requisitos o Acciones Prácticas**: Consecuencias o pasos concretos en sede paraguaya.
            Si el fragmento capturado es parcial o corresponde a un índice de navegación, indícalo con claridad y sintetiza lo efectivamente visible sin inventar artículos ausentes.
            """.trimIndent()
        } else {
            """
            El usuario tiene abierto el portal oficial "$pageTitle" ($pageUrl), pero la página aún no expuso texto seleccionable suficiente en el WebView.
            Explica brevemente qué normativa o trámite oficial paraguayo suele consultarse en "$pageUrl" y qué pasos seguir para extraer un artículo específico allí.
            """.trimIndent()
        }
        return streamWithFallback(chatPrimaryModel, chatFallbackModel) { model ->
            model.generateContentStream(prompt)
                .map { chunk -> chunk.text.orEmpty() }
        }
    }

    fun streamGuestInitialQuery(question: String): Flow<String> {
        val cleanQuestion = question.trim().take(2000)
        val prompt = """
            Modo Ciudadano (Invitado) - Consulta Inicial Pública:
            Responde en español sencillo, amigable y preciso según la legislación vigente de la República del Paraguay:
            "$cleanQuestion"

            Incluye:
            - Explicación clara de tus derechos u opciones en 1 o 2 párrafos.
            - Qué institución paraguaya atiende el trámite (ej. MTESS, SEDECO, Juzgado de Paz, Defensoría Pública, Comisaría) o qué documentos reunir.
            - Breve recordatorio de que es una orientación informativa inicial.
        """.trimIndent()
        return quickPortalModel.generateContentStream(prompt)
            .map { chunk -> chunk.text.orEmpty() }
    }
}
