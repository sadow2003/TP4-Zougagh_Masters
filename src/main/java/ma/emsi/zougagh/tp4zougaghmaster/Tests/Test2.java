package ma.emsi.zougagh.tp4zougaghmaster.Tests;


import java.util.logging.ConsoleHandler;
import java.util.logging.Level;
import java.util.logging.Logger;

// Imports du Test 1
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
import dev.langchain4j.model.embedding.EmbeddingModel.*; // Correction du Test 1
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.model.googleai.GoogleAiGeminiChatModel; // Note: L'import a changé dans les versions récentes
import dev.langchain4j.model.output.Response;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import ma.emsi.zougagh.tp4zougaghmaster.Llm.Assistant;


import java.util.List;
import java.util.Scanner;

public class Test2 {

    // (NOUVELLE MÉTHODE demandée par le Test 2)
    private static void configureLogger() {
        // Configure le logger sous-jacent (java.util.logging)
        Logger packageLogger = Logger.getLogger("dev.langchain4j");
        packageLogger.setLevel(Level.FINE); // Ajuster niveau
        // Ajouter un handler pour la console pour faire afficher les logs
        ConsoleHandler handler = new ConsoleHandler();
        handler.setLevel(Level.FINE);
        packageLogger.addHandler(handler);
    }

    public static void main(String[] args) {

        // (NOUVEL APPEL de la méthode de logging)
        configureLogger();

        // Clé API Gemini (lue depuis la variable d'environnement)
        String apiKey = System.getenv("TP2_ZougaghMounsif");

        // (MODIFICATION : .logRequestsAndResponses(true) est ajouté)
        ChatModel model = GoogleAiGeminiChatModel.builder()
                .apiKey(apiKey)
                .modelName("gemini-2.5-flash")
                .temperature(0.3)
                .logRequestsAndResponses(true) // <-- MODIFICATION DU TEST 2
                .build();

        // --- PHASE 1: INGESTION ---

        String nomDocument = "agentsmcp.pdf";
        DocumentParser documentParser= new ApacheTikaDocumentParser();
        Document document = FileSystemDocumentLoader.loadDocument(nomDocument,documentParser);

        // 4. Création d'un DocumentSplitter
        DocumentSplitter splitter = DocumentSplitters.recursive(300, 30);
        List<TextSegment> segments = splitter.split(document);

        // 5. Création d'un modèle d'embedding (local - Correction du Test 1)
        EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();

        // 6. Créer les embeddings pour les segments
        Response<List<Embedding>> embeddingsResponse = embeddingModel.embedAll(segments);
        List<Embedding> embeddings = embeddingsResponse.content();

        // 7. Ajouter dans un EmbeddingStore en mémoire
        EmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();
        embeddingStore.addAll(embeddings, segments);

        System.out.println("Phase 1 (Ingestion) terminée.");

        // --- PHASE 2: UTILISATION (RAG) ---

        // 8. Création du ContentRetriever
        ContentRetriever contentRetriever = EmbeddingStoreContentRetriever.builder()
                .embeddingStore(embeddingStore)
                .embeddingModel(embeddingModel)
                .maxResults(2)
                .minScore(0.5)
                .build();

        // 9. Ajout d'une mémoire
        ChatMemory chatMemory = MessageWindowChatMemory.withMaxMessages(10);

        // 10. Création de l'assistant
        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(chatMemory)
                .contentRetriever(contentRetriever)
                .build();

        // 11. Boucle de questions
        System.out.println("Bonjour ! Posez-moi des questions sur le document.");
        Scanner scanner = new Scanner(System.in);
        while (true) {
            System.out.print("Vous : ");
            String userMessage = scanner.nextLine();

            if ("exit".equalsIgnoreCase(userMessage)) {
                System.out.println("Au revoir !");
                break;
            }

            String response = assistant.chat(userMessage);
            System.out.println("Assistant : " + response);
        }
        scanner.close();
    }
}
