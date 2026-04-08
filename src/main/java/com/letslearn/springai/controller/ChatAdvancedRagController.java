package com.letslearn.springai.controller;

import com.letslearn.springai.helper.Helper;
import com.letslearn.springai.service.ChatAdvancedRAGService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

@RestController
@RequestMapping("/advanced-rag")
public class ChatAdvancedRagController {

    @Autowired
    private ChatAdvancedRAGService chatAdvancedRAGService;

    public ChatAdvancedRagController(ChatAdvancedRAGService chatAdvancedRAGService) {
        this.chatAdvancedRAGService = chatAdvancedRAGService;
    }

    @GetMapping("/load-data")
    public ResponseEntity<String> loadDataToVectorDb(){
        this.chatAdvancedRAGService.saveData(Helper.getData());
        return ResponseEntity.ok("Loaded");
    }

    @GetMapping("/chat")
    public ResponseEntity<String> getResponse(
            @RequestParam(name="query") String query)
    {
        return ResponseEntity.ok(chatAdvancedRAGService.getResponse(query));
    }

}
