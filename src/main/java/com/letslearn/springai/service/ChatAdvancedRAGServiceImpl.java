package com.letslearn.springai.service;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.advisor.vectorstore.QuestionAnswerAdvisor;
import org.springframework.ai.document.Document;
import org.springframework.ai.rag.advisor.RetrievalAugmentationAdvisor;
import org.springframework.ai.rag.generation.augmentation.ContextualQueryAugmenter;
import org.springframework.ai.rag.preretrieval.query.expansion.MultiQueryExpander;
import org.springframework.ai.rag.preretrieval.query.transformation.RewriteQueryTransformer;
import org.springframework.ai.rag.preretrieval.query.transformation.TranslationQueryTransformer;
import org.springframework.ai.rag.retrieval.join.ConcatenationDocumentJoiner;
import org.springframework.ai.rag.retrieval.search.VectorStoreDocumentRetriever;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.Resource;
import org.springframework.stereotype.Service;

import java.util.List;
import java.util.stream.Collectors;

@Service
public class ChatAdvancedRAGServiceImpl implements ChatAdvancedRAGService {

    /*
     * Logger for debugging RAG flow.
     *
     * Mainly useful for:
     * - checking what context was retrieved
     * - verifying whether vector search is returning useful chunks
     * - comparing manual RAG vs advisor-based RAG behavior
     */
    private static final Logger logger =
            LoggerFactory.getLogger(ChatAdvancedRAGServiceImpl.class);

    /*
     * ChatClient is used to build and execute the final AI request.
     *
     * In this class, ChatClient is not doing retrieval itself.
     * Retrieval happens through VectorStore, and then ChatClient uses
     * the retrieved context to generate the final answer.
     */
    private final ChatClient chatClient;

    /*
     * VectorStore is the abstraction over the embedding-backed store
     * that holds your indexed documents.
     *
     * Typical responsibilities:
     * - store document embeddings
     * - run similarity search against a user query
     * - return the most relevant documents
     */
    private final VectorStore vectorStore;

    public ChatAdvancedRAGServiceImpl(ChatClient chatClient, VectorStore vectorStore) {
        this.chatClient = chatClient;
        this.vectorStore = vectorStore;
    }

    /*
     * External system prompt file.
     *
     * In a RAG flow, the system prompt often contains instructions like:
     * - answer only from provided context
     * - do not hallucinate
     * - say when information is not found
     */
    @Value("classpath:prompts/system-message.st")
    private Resource systemMessage;

    /*
     * External user prompt file.
     *
     * Usually contains the actual question template such as:
     * "Answer the following question: {query}"
     */
    @Value("classpath:prompts/user-message.st")
    private Resource userMessage;

    /*
     * --------------------------------------------------------------
     * CONCEPT 1: Save raw text into the vector store
     * --------------------------------------------------------------
     *
     * This method converts plain text strings into Spring AI Document
     * objects and stores them in the vector database.
     *
     * Why Document?
     * Spring AI vector stores work with Document objects because a document
     * can hold both text and optional metadata. [web:113][web:111]
     */
    @Override
    public void saveData(List<String> list) {

        List<Document> documentList = list.stream()
                .map(Document::new)
                .collect(Collectors.toList());
        /*
         * Convert each plain String into a Document object.
         *
         * Example:
         * "Spring AI supports advisors"
         * becomes
         * new Document("Spring AI supports advisors")
         */

        this.vectorStore.add(documentList);
        /*
         * Add all documents to the vector store.
         *
         * Behind the scenes, the vector store implementation typically:
         * - generates embeddings for the text
         * - stores vectors plus original text
         * - makes them searchable via similarity search
         */
    }

    @Override
    public String getResponse(String userQuery) {

        RetrievalAugmentationAdvisor retrievalAugmentationAdvisor = RetrievalAugmentationAdvisor
                // 1. Pre-Retrieval Phase
                .builder()
                .queryTransformers(
                        RewriteQueryTransformer
                                .builder()
                                .chatClientBuilder(chatClient.mutate().clone())
                                .build(),
                        TranslationQueryTransformer
                                .builder()
                                .chatClientBuilder(chatClient.mutate().clone())
                                .targetLanguage("english")
                                .build()
                )
                .queryExpander(MultiQueryExpander
                        .builder()
                        .chatClientBuilder(chatClient
                                .mutate()
                                .clone())
                        .build()
                )
                // 2. Retrieval Phase
                .documentRetriever(VectorStoreDocumentRetriever
                        .builder()
                        .vectorStore(vectorStore)
                        .topK(3)
                        .similarityThreshold(0.3)
                        .build()
                )
                // 3. Post-Retrieval Phase
                .documentJoiner(new ConcatenationDocumentJoiner())
                .queryAugmenter(ContextualQueryAugmenter
                        .builder()
                        .build())
                .build();

        return chatClient
                .prompt(userQuery)
                .advisors(retrievalAugmentationAdvisor)
                .call()
                .content();
    }


}



