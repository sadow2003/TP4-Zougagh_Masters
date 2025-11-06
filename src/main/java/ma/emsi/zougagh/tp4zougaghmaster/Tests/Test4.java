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
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import ma.emsi.zougagh.tp4zougaghmaster.Llm.Assistant;

import java.net.URISyntaxException;
import java.net.URL;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Collection;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Scanner;
import java.util.logging.ConsoleHandler;
import java.util.logging.Level;
import java.util.logging.Logger;

// NOUVEAUX IMPORTS pour le Test 4
import dev.langchain4j.model.input.PromptTemplate;
import dev.langchain4j.rag.query.Query;
import dev.langchain4j.rag.query.router.QueryRouter;


public class Test4{

    private static void configureLogger() {
        Logger packageLogger = Logger.getLogger("dev.langchain4j");
        packageLogger.setLevel(Level.FINE);
        ConsoleHandler handler = new ConsoleHandler();
        handler.setLevel(Level.FINE);
        packageLogger.addHandler(handler);
    }

    // (Helper 'ingestDocument' du Test 3)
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

    static class RagOuPasRouter implements QueryRouter {

        private final ChatModel chatModel;
        private final ContentRetriever ragRetriever;
        private final PromptTemplate promptTemplate;

        RagOuPasRouter(ChatModel chatModel, ContentRetriever ragRetriever) {
            this.chatModel = chatModel;
            this.ragRetriever = ragRetriever;
            // Le template de prompt demandé par le TP
            this.promptTemplate = PromptTemplate.from(
                    "La requête suivante porte-t-elle sur l'IA, les agents, ou le RAG ?\n" +
                            "Réponds seulement par 'oui' ou 'non'.\n" +
                            "Requête : {{requete}}"
            );
        }

        @Override
        public Collection<ContentRetriever> route(Query query) {
            // 1. Créer le prompt en utilisant le template
            Map<String, Object> variables = Collections.singletonMap("requete", query.text());
            String prompt = promptTemplate.apply(variables).text();

            // 2. Interroger le LM (sans AiServices)
            String reponse = chatModel.chat(prompt);

            // Log pour voir la décision
            System.out.println("[Router] Décision du LM : '" + reponse + "'");

            // 3. Analyser la réponse
            if (reponse.toLowerCase().contains("oui")) {
                // Oui, la question est pertinente, on active le RAG
                return Collections.singletonList(ragRetriever);
            } else {
                // Non, c'est "Bonjour" ou hors sujet, on n'active pas le RAG
                return Collections.emptyList();
            }
        }
    }


    public static void main(String[] args) {
        configureLogger(); // Activer les logs
        String apiKey = System.getenv("TP2_ZougaghMounsif");

        // Un modèle pour le routage (rapide, température 0.0)
        ChatModel routingModel = GoogleAiGeminiChatModel.builder()
                .apiKey(apiKey)
                .modelName("gemini-2.5-flash")
                .temperature(0.0)
                .logRequestsAndResponses(true)
                .build();

        // Un modèle pour la réponse finale (peut être différent)
        ChatModel answerModel = GoogleAiGeminiChatModel.builder()
                .apiKey(apiKey)
                .modelName("gemini-2.5-flash")
                .temperature(0.3)
                .logRequestsAndResponses(true)
                .build();

        EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();

        // --- Phase 1 : Ingestion (Un seul document) ---
        EmbeddingStore<TextSegment> storeIA = ingestDocument(Path.of("agentsmcp.pdf"), embeddingModel);

        // Créer le ContentRetriever pour ce document
        ContentRetriever retrieverIA = EmbeddingStoreContentRetriever.builder()
                .embeddingStore(storeIA)
                .embeddingModel(embeddingModel)
                .maxResults(2)
                .minScore(0.5)
                .build();

        // --- Phase 2 : Configuration du Routage Perso ---

        // 1. Créer une instance de notre routeur personnalisé
        QueryRouter customRouter = new RagOuPasRouter(routingModel, retrieverIA);

        // 2. Créer le RetrievalAugmentor avec notre routeur
        RetrievalAugmentor retrievalAugmentor = DefaultRetrievalAugmentor.builder()
                .queryRouter(customRouter)
                .build();

        // 3. Créer l'assistant
        ChatMemory chatMemory = MessageWindowChatMemory.withMaxMessages(10);
        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(answerModel)
                .chatMemory(chatMemory)
                .retrievalAugmentor(retrievalAugmentor)
                .build();

        // --- Phase 3 : Test ---
        System.out.println("Bonjour ! Posez-moi des questions sur l'IA (ou dites juste bonjour).");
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