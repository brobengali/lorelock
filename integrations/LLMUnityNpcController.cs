using System;
using UnityEngine;
using LLMUnity;

[Serializable]
public class NPCEngineResponse
{
    public string lore_check;
    public string emotion;
    public string dialogue;
    public string action_trigger;
}

public class LLMUnityNpcController : MonoBehaviour
{
    [Header("LLMUnity References")]
    public LLMAgent llmAgent;
    public TextAsset gbnfGrammarFile;

    private void Start()
    {
        if (gbnfGrammarFile != null)
        {
            llmAgent.grammar = gbnfGrammarFile.text;
        }
    }

    public void SendPlayerLine(string worldStateJson, string playerInput)
    {
        string prompt = $"[WORLD_STATE]: {worldStateJson}\nPlayer: {playerInput}";
        _ = llmAgent.Chat(prompt, HandleReply, OnCompleted);
    }

    private void HandleReply(string partialOrFullJson)
    {
        // Streaming callback; parse final payload in OnCompleted for UI/TTS dispatch.
    }

    private void OnCompleted()
    {
        // Example: parse final JSON into NPCEngineResponse and trigger Animator/QuestManager.
        Debug.Log("NPC turn completed.");
    }

    public static NPCEngineResponse ParseResponse(string rawJson)
    {
        return JsonUtility.FromJson<NPCEngineResponse>(rawJson);
    }
}
