package com.letslearn.springai.service;

import java.util.List;

public interface ChatAdvancedRAGService {

    void saveData(List<String> list);
    String getResponse(String userQuery);

}
