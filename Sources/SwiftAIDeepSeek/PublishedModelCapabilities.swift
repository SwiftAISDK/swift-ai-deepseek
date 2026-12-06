import SwiftAIProvider

/// Endpoint metadata from the published npm model catalog. No credentials are required.
public func deepSeekModelCapabilities(_ modelID: String) -> AIModelCapabilityDescription? {
    publishedModelCatalog.description(for: modelID)
}

// Source: @ai-sdk/deepseek@3.0.94 published model capability lookup.
private let publishedModelCatalog = try! AIModelCapabilityCatalog(
    provider: "deepseek",
    groupsJSON: #"""
    [
      {
        "endpoints": {
          "chat": {
            "capabilities": {
              "inputs": {
                "audio": false,
                "image": false
              },
              "objectGeneration": true,
              "reasoning": {
                "assistantHistory": true,
                "configurable": true,
                "efforts": [
                  "low",
                  "high",
                  "max"
                ],
                "enabledByDefault": true,
                "support": true
              },
              "sampling": {
                "logprobs": true,
                "penalties": false,
                "seed": false,
                "temperature": {
                  "condition": "Only effective when thinking is disabled."
                },
                "topK": false,
                "topP": {
                  "condition": "Only effective when thinking is disabled."
                }
              },
              "structuredOutput": {
                "jsonSchema": false
              },
              "textGeneration": true,
              "tools": {
                "streaming": true,
                "strict": "unknown",
                "usage": true
              }
            },
            "operation": "language",
            "providerOptions": {
              "logprobs": {
                "description": "Return token log probabilities.",
                "support": true
              },
              "reasoningEffort": {
                "description": "Thinking strength for reasoning models.",
                "support": true
              },
              "strictJsonSchema": {
                "description": "Use strict JSON schema validation on supporting endpoints.",
                "support": {
                  "condition": "Requires a serving endpoint with JSON schema response formatting."
                }
              },
              "thinking": {
                "description": "Enable or disable thinking.",
                "support": true
              },
              "topLogprobs": {
                "description": "Number of token log probabilities to return.",
                "support": true
              },
              "userId": {
                "description": "End-user identifier for request isolation.",
                "support": true
              }
            }
          },
          "responses": {
            "capabilities": {
              "inputs": {
                "audio": false,
                "image": false
              },
              "objectGeneration": true,
              "reasoning": {
                "assistantHistory": true,
                "configurable": true,
                "efforts": [
                  "low",
                  "high",
                  "max"
                ],
                "enabledByDefault": true,
                "support": true
              },
              "sampling": {
                "logprobs": true,
                "penalties": false,
                "seed": false,
                "temperature": {
                  "condition": "Only effective when thinking is disabled."
                },
                "topK": false,
                "topP": {
                  "condition": "Only effective when thinking is disabled."
                }
              },
              "structuredOutput": {
                "jsonSchema": "unknown"
              },
              "textGeneration": true,
              "tools": {
                "streaming": true,
                "strict": "unknown",
                "usage": true
              }
            },
            "operation": "language"
          }
        },
        "modelIDs": [
          "deepseek-flash",
          "deepseek-v4-pro"
        ]
      },
      {
        "endpoints": {
          "chat": {
            "capabilities": {
              "inputs": {
                "audio": false,
                "image": false
              },
              "objectGeneration": true,
              "reasoning": {
                "assistantHistory": true,
                "configurable": true,
                "efforts": [
                  "low",
                  "high",
                  "max"
                ],
                "enabledByDefault": true,
                "support": true
              },
              "sampling": {
                "logprobs": true,
                "penalties": false,
                "seed": false,
                "temperature": {
                  "condition": "Only effective when thinking is disabled."
                },
                "topK": false,
                "topP": {
                  "condition": "Only effective when thinking is disabled."
                }
              },
              "structuredOutput": {
                "jsonSchema": false
              },
              "textGeneration": true,
              "tools": {
                "streaming": true,
                "strict": "unknown",
                "usage": true
              }
            },
            "operation": "language",
            "providerOptions": {
              "logprobs": {
                "description": "Return token log probabilities.",
                "support": true
              },
              "reasoningEffort": {
                "description": "Thinking strength for reasoning models.",
                "support": true
              },
              "strictJsonSchema": {
                "description": "Use strict JSON schema validation on supporting endpoints.",
                "support": {
                  "condition": "Requires a serving endpoint with JSON schema response formatting."
                }
              },
              "thinking": {
                "description": "Enable or disable thinking.",
                "support": true
              },
              "topLogprobs": {
                "description": "Number of token log probabilities to return.",
                "support": true
              },
              "userId": {
                "description": "End-user identifier for request isolation.",
                "support": true
              }
            }
          }
        },
        "modelIDs": [
          "deepseek-v4-flash"
        ]
      },
      {
        "endpoints": {
          "chat": {
            "capabilities": {
              "inputs": {
                "audio": false,
                "image": true
              },
              "objectGeneration": true,
              "reasoning": {
                "assistantHistory": true,
                "configurable": true,
                "efforts": [
                  "low",
                  "high",
                  "max"
                ],
                "enabledByDefault": true,
                "support": true
              },
              "sampling": {
                "logprobs": true,
                "penalties": false,
                "seed": false,
                "temperature": {
                  "condition": "Only effective when thinking is disabled."
                },
                "topK": false,
                "topP": {
                  "condition": "Only effective when thinking is disabled."
                }
              },
              "structuredOutput": {
                "jsonSchema": false
              },
              "textGeneration": true,
              "tools": {
                "streaming": true,
                "strict": "unknown",
                "usage": true
              }
            },
            "operation": "language",
            "providerOptions": {
              "logprobs": {
                "description": "Return token log probabilities.",
                "support": true
              },
              "reasoningEffort": {
                "description": "Thinking strength for reasoning models.",
                "support": true
              },
              "strictJsonSchema": {
                "description": "Use strict JSON schema validation on supporting endpoints.",
                "support": {
                  "condition": "Requires a serving endpoint with JSON schema response formatting."
                }
              },
              "thinking": {
                "description": "Enable or disable thinking.",
                "support": true
              },
              "topLogprobs": {
                "description": "Number of token log probabilities to return.",
                "support": true
              },
              "userId": {
                "description": "End-user identifier for request isolation.",
                "support": true
              }
            }
          }
        },
        "modelIDs": [
          "deepseek-v4-flash-vision-exp"
        ]
      }
    ]
    """#
)
