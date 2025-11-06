package ma.emsi.zougagh.tp4zougaghmaster.Tests;


// Imports des tests précédents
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
import dev.langchain4j.model.googleai.GoogleAiGeminiChatModel;
import dev.langchain4j.model.output.Response;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.rag.query.router.DefaultQueryRouter; // Nouveau
import dev.langchain4j.rag.query.router.QueryRouter;         // Nouveau
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import ma.emsi.zougagh.tp4zougaghmaster.Llm.Assistant;

// Imports des utilitaires
import java.net.URISyntaxException;
import java.net.URL;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import java.util.Scanner;
import java.util.logging.ConsoleHandler;
import java.util.logging.Level;
import java.util.logging.Logger;

// NOUVEAUX IMPORTS pour le Test 5
import dev.langchain4j.rag.content.retriever.WebSearchContentRetriever;
import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.tavily.TavilyWebSearchEngine;


public class Test5 {


    private static void configureLogger() {
        Logger packageLogger = Logger.getLogger("dev.langchain4j");
        packageLogger.setLevel(Level.FINE);
        ConsoleHandler handler = new ConsoleHandler();
        handler.setLevel(Level.FINE);
        packageLogger.addHandler(handler);
    }

    // (Helper 'ingestDocument' du Test 3/4)
    private static EmbeddingStore<TextSegment> ingestDocument(Path documentPath, EmbeddingModel embeddingModel) {
        DocumentParser parser = new ApacheTikaDocumentParser();
        Document document = FileSystemDocumentLoader.loadDocument(documentPath, parser);
        DocumentSplitter splitter = DocumentSplitters.recursive(300, 30);
        List<TextSegment> segments = splitter.split(document);
        Response<List<Embedding>> embeddingsResponse = embeddingModel.embedAll(segments);
        List<Embedding> embeddings = embeddingsResponse.content();
        EmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();
        embeddingStore.addAll(embeddings, segments);
        System.out.println("Ingestion terminée pour: " + documentPath.getFileName() + " (" + segments.size() + " segments)");
        return embeddingStore;
    }

    public static void main(String[] args) {
        configureLogger(); // Activer les logs (recommandé)

        // 1. Récupération des clés API
        String geminiApiKey = System.getenv("TP2_ZougaghMounsif");
        String tavilyApiKey = System.getenv("TP4-Masters");

        if (tavilyApiKey == null || tavilyApiKey.isEmpty()) {
            System.err.println("ERREUR: La variable d'environnement TAVILY_API_KEY n'est pas définie.");
            return;
        }

        ChatModel model = GoogleAiGeminiChatModel.builder()
                .apiKey(geminiApiKey)
                .modelName("gemini-2.5-flash")
                .temperature(0.3)
                .logRequestsAndResponses(true)
                .build();

        EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();

        // --- Phase 1 : Ingestion du RAG naïf (document local) ---
        EmbeddingStore<TextSegment> storeIA = ingestDocument(Path.of("agentsmcp.pdf"), embeddingModel);

        // Création du Retriever 1 (PDF Local)
        ContentRetriever retrieverPDF = EmbeddingStoreContentRetriever.builder()
                .embeddingStore(storeIA)
                .embeddingModel(embeddingModel)
                .maxResults(2)
                .minScore(0.5)
                .build();

        // --- Phase 2 : Configuration du RAG Web (Test 5) ---

        // 2. Création du WebSearchEngine (Tavily)
        WebSearchEngine webSearchEngine = TavilyWebSearchEngine.builder()
                .apiKey(tavilyApiKey)
                .build();

        // 3. Création du Retriever 2 (Web)
        ContentRetriever retrieverWeb = WebSearchContentRetriever.builder()
                .webSearchEngine(webSearchEngine)
                .maxResults(2) // Demandons 2 résultats du web aussi
                .build();

        // 4. Création du QueryRouter (DefaultQueryRouter)
        // Ce routeur enverra la requête aux DEUX retrievers
        QueryRouter queryRouter = new DefaultQueryRouter(retrieverPDF, retrieverWeb);

        // 5. Création du RetrievalAugmentor
        RetrievalAugmentor retrievalAugmentor = DefaultRetrievalAugmentor.builder()
                .queryRouter(queryRouter)
                .build();

        // 6. Création de l'assistant
        ChatMemory chatMemory = MessageWindowChatMemory.withMaxMessages(10);
        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(chatMemory)
                .retrievalAugmentor(retrievalAugmentor)
                .build();

        // --- Phase 3 : Test ---
        System.out.println("Bonjour ! Posez-moi des questions sur l'IA (PDF) ou sur l'actualité (Web).");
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
