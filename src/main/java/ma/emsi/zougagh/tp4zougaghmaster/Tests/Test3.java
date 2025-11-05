package ma.emsi.zougagh.tp4zougaghmaster.Tests;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentParser;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.loader.FileSystemDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.memory.ChatMemory;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.*;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.model.googleai.GoogleAiGeminiChatModel; // Gardez l'import de votre version
import dev.langchain4j.model.output.Response;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import ma.emsi.zougagh.tp4zougaghmaster.Llm.Assistant;

import java.util.logging.ConsoleHandler;
import java.util.logging.Level;
import java.util.logging.Logger;

import java.nio.file.Path;
import java.util.List;
import java.util.Scanner;

import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.rag.query.router.LanguageModelQueryRouter;
import dev.langchain4j.rag.query.router.QueryRouter;
import java.util.HashMap;
import java.util.Map;

public class Test3{
    // (Helper copié du Test 2)
    private static void configureLogger() {
        Logger packageLogger = Logger.getLogger("dev.langchain4j");
        packageLogger.setLevel(Level.FINE);
        ConsoleHandler handler = new ConsoleHandler();
        handler.setLevel(Level.FINE);
        packageLogger.addHandler(handler);
    }

    private static EmbeddingStore<TextSegment> ingestDocument(Path documentPath, EmbeddingModel embeddingModel) {
        // 2. Parser
        DocumentParser parser = new ApacheTikaDocumentParser();
        // 3. Charger
        Document document = FileSystemDocumentLoader.loadDocument(documentPath, parser);
        // 4. Splitter
        DocumentSplitter splitter = DocumentSplitters.recursive(300, 30);
        List<TextSegment> segments = splitter.split(document);
        // 6. Embeddings
        Response<List<Embedding>> embeddingsResponse = embeddingModel.embedAll(segments);
        List<Embedding> embeddings = embeddingsResponse.content();
        // 7. Stocker
        EmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();
        embeddingStore.addAll(embeddings, segments);

        System.out.println("Ingestion terminée pour: " + documentPath.getFileName() + " (" + segments.size() + " segments)");
        return embeddingStore;
    }

    public static void main(String[] args) {
        // Activer le logging pour voir le routage !
        configureLogger();

        String apiKey = System.getenv("TP2_ZougaghMounsif");

        ChatModel model = GoogleAiGeminiChatModel.builder()
                .apiKey(apiKey)
                .modelName("gemini-2.5-flash")
                .temperature(0.0) // 0.0 pour un routage déterministe
                .logRequestsAndResponses(true)
                .build();

        EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();

        // --- Phase 1 : Ingestion des 2 documents ---
        // (Utilisation de la nouvelle méthode)
        EmbeddingStore<TextSegment> storeIA = ingestDocument(Path.of("agentsmcp.pdf"), embeddingModel);
        EmbeddingStore<TextSegment> storeHistoire = ingestDocument(Path.of(("entrepreneur.pdf")), embeddingModel); // REMPLACEZ par votre 2e PDF

        // --- Phase 2 : Récupération et Routage ---

        // 1. Créer 2 ContentRetrievers
        ContentRetriever retrieverIA = EmbeddingStoreContentRetriever.builder()
                .embeddingStore(storeIA)
                .embeddingModel(embeddingModel)
                .maxResults(2)
                .minScore(0.5)
                .build();

        ContentRetriever retrieverHistoire = EmbeddingStoreContentRetriever.builder()
                .embeddingStore(storeHistoire)
                .embeddingModel(embeddingModel)
                .maxResults(2)
                .minScore(0.5)
                .build();

        // 2. Créer le QueryRouter
        // 3. Créer la Map de description pour le LM
        Map<ContentRetriever, String> retrieverMap = new HashMap<>();
        retrieverMap.put(retrieverIA, "Informations sur l'intelligence artificielle, les agents, et le RAG (Retrieval-Augmented Generation)");
        retrieverMap.put(retrieverHistoire, "Informations sur l'histoire, la politique, ou des sujets généraux non techniques");

        // 4. Instancier le LanguageModelQueryRouter
        QueryRouter queryRouter = new LanguageModelQueryRouter(model, retrieverMap);

        // 5. Créer une instance de RetrievalAugmentor
        RetrievalAugmentor retrievalAugmentor = DefaultRetrievalAugmentor.builder()
                .queryRouter(queryRouter)
                .build();

        // 6. Création de l'assistant (avec le RetrievalAugmentor)
        ChatMemory chatMemory = MessageWindowChatMemory.withMaxMessages(10);

        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(model) // Le modèle pour la réponse finale
                .chatMemory(chatMemory)
                .retrievalAugmentor(retrievalAugmentor) // <-- NOUVELLE MÉTHODE
                .build();

        // --- Phase 3 : Test ---
        System.out.println("Bonjour ! Posez-moi des questions sur l'IA ou sur l'histoire.");
        Scanner scanner = new Scanner(System.in);
        while (true) {
            System.out.print("Vous : ");
            String userMessage = scanner.nextLine();
            if ("exit".equalsIgnoreCase(userMessage)) break;

            String response = assistant.chat(userMessage);
            System.out.println("Assistant : " + response);
        }
        scanner.close();
    }
}
