// geminiService.ts - FLASH-ONLY OPTIMIZED FOR LARGE PROJECTS

import { GoogleGenAI, Type, Schema, GenerateContentResponse } from "@google/genai";
import { AspectRatio, ScriptResponse, VehicleAnalysis, SceneData } from "../types";

// --- KEY ROTATION MANAGER ---
let userApiKeys: string[] = [];
let currentKeyIndex = 0;

export const setApiKeys = (keys: string[]) => {
  userApiKeys = keys.filter(k => k.trim() !== "");
  currentKeyIndex = 0;
};

const getEnvApiKey = () => {
  try {
    return process.env.API_KEY;
  } catch {
    return undefined;
  }
};

const getClient = () => {
  const envKey = getEnvApiKey();
  const key = userApiKeys.length > 0 
    ? userApiKeys[currentKeyIndex] 
    : envKey;

  if (!key) {
    throw new Error("No API Key available. Please add a key in settings.");
  }
  return new GoogleGenAI({ apiKey: key });
};

// --- IMPROVED ERROR HANDLING WITH TIMEOUT ROTATION ---
const executeWithKeyRotation = async <T>(operation: (ai: GoogleGenAI) => Promise<T>): Promise<T> => {
  const totalKeys = Math.max(userApiKeys.length, 1); 
  let attempts = 0;
  const maxRetriesPerKey = 3; 

  while (true) {
    try {
      const ai = getClient();
      return await operation(ai);
    } catch (error: any) {
      attempts++;

      // ✅ Handle Timeout Errors
      const isTimeout = error.message?.includes("timed out") || error.message?.includes("timeout");
      if (isTimeout && userApiKeys.length > 1) {
        console.warn(`Key ${currentKeyIndex} timeout. Rotating to next key...`);
        currentKeyIndex = (currentKeyIndex + 1) % userApiKeys.length;
        attempts = 0;
        continue;
      }

      // 503/500 - Exponential Backoff
      if (error.status === 503 || error.status === 500 || error.message?.includes("overloaded")) {
        if (attempts <= maxRetriesPerKey) {
          const delay = Math.pow(2, attempts) * 1000;
          console.warn(`Model overloaded. Retrying in ${delay}ms...`);
          await new Promise(resolve => setTimeout(resolve, delay));
          continue;
        }
      }

      // 429 - Quota Exceeded
      const isQuotaError = error.message?.includes("429") || error.status === 429;
      if (isQuotaError && userApiKeys.length > 1) {
        console.warn(`Key ${currentKeyIndex} quota exceeded. Rotating...`);
        currentKeyIndex = (currentKeyIndex + 1) % userApiKeys.length;
        attempts = 0;
        continue;
      }
      
      throw error;
    }
  }
};

// --- TIMEOUT HELPER ---
const withTimeout = <T>(promise: Promise<T>, timeoutMs: number, errorMessage: string): Promise<T> => {
  let timer: any;
  const timeoutPromise = new Promise<T>((_, reject) => {
    timer = setTimeout(() => reject(new Error(errorMessage)), timeoutMs);
  });
  return Promise.race([
    promise.then(val => { clearTimeout(timer); return val; }),
    timeoutPromise
  ]);
};

// --- ANALYZE VEHICLE (FLASH-ONLY) ---
export const analyzeVehicle = async (
  idea: string,
  imageBase64: string | null
): Promise<VehicleAnalysis> => {
  return executeWithKeyRotation(async (ai) => {
    const prompt = `
      Role: Master Automotive Restoration Engineer, Director of Photography (DOP).
      Task: Analyze the vehicle based on user idea/image to create a Restoration Plan and Cinematic Style.
      
      CORE PHILOSOPHY: "RESTORE FIRST, REPLACE LAST". 
      
      User Idea: "${idea}"

      REQUIREMENT: Return valid JSON with keys: brand, model, year, features, restorePlan, lightingMood, fullAnalysisTextEn, fullAnalysisTextVi.

      CONTENT REQUIREMENTS for 'fullAnalysisTextEn' (Markdown):
      
      1. ## Identification
         - Brand, Model, Year.

      2. ## CINEMATIC ATMOSPHERE (Lighting & Mood)
         - **Lighting Mood:** Define the specific lighting consistency for the workshop. 

      3. ## ANATOMY BREAKDOWN (The Quartet)
         - **The Heart (Engine):** Type, Cooling, Transmission.
         - **The Bones (Frame):** Monocoque/Frame type.
         - **The Face (Body):** Material, Paint condition.
         - **The Cabin (Interior):** Leather/Fabric, Dashboard material, condition.

      4. ## RESTORATION PLAN (Strict Workflow)
         ### Phase A: DISASSEMBLY
         ### Phase B: RESTORATION METHODS
         ### Phase C: ASSEMBLY

      'fullAnalysisTextVi' must be a faithful Vietnamese translation.
    `;

    const schema: Schema = {
      type: Type.OBJECT,
      properties: {
        brand: { type: Type.STRING },
        model: { type: Type.STRING },
        year: { type: Type.STRING },
        features: { type: Type.STRING },
        restorePlan: { type: Type.STRING },
        lightingMood: { type: Type.STRING },
        fullAnalysisTextEn: { type: Type.STRING },
        fullAnalysisTextVi: { type: Type.STRING }
      },
      required: ["brand", "model", "year", "lightingMood", "fullAnalysisTextEn", "fullAnalysisTextVi"]
    };

    const parts: any[] = [{ text: prompt }];
    if (imageBase64) {
      const base64Data = imageBase64.replace(/^data:image\/\w+;base64,/, "");
      parts.unshift({
        inlineData: {
          mimeType: 'image/png',
          data: base64Data
        }
      });
    }

    const response = await ai.models.generateContent({
      model: "gemini-2.5-flash", // ✅ FLASH-ONLY
      contents: { parts },
      config: {
        responseMimeType: "application/json",
        responseSchema: schema
      }
    });

    if (!response.text) throw new Error("Could not analyze vehicle");
    return JSON.parse(response.text) as VehicleAnalysis;
  });
};

// --- SCRIPT GENERATION (FLASH-ONLY WITH LARGE BATCHES) ---
export const generateRestorationScript = async (
  idea: string,
  sceneCount: number,
  aspectRatio: AspectRatio,
  analysisData?: VehicleAnalysis
): Promise<ScriptResponse> => {
  return executeWithKeyRotation(async (ai) => {
    
    // ✅ FLASH-ONLY STRATEGY
    const MODEL = "gemini-2.5-flash";
    
    // ✅ DYNAMIC BATCH SIZE for Large Projects
    // Larger batches = fewer API calls = faster overall
    let BATCH_SIZE: number;
    if (sceneCount <= 10) {
      BATCH_SIZE = 5;   // Small: 5 scenes/batch
    } else if (sceneCount <= 30) {
      BATCH_SIZE = 8;   // Medium: 8 scenes/batch
    } else if (sceneCount <= 60) {
      BATCH_SIZE = 10;  // Large: 10 scenes/batch
    } else {
      BATCH_SIZE = 12;  // XL: 12 scenes/batch (60+ scenes)
    }
    
    const totalBatches = Math.ceil(sceneCount / BATCH_SIZE);
    
    // ✅ ADAPTIVE TIMEOUT: Base 60s + 8s per scene
    // Example: 10 scenes = 60s + 80s = 140s (2.3 minutes)
    const TIMEOUT_PER_BATCH = 60000 + (BATCH_SIZE * 8000);
    
    let allScenes: SceneData[] = [];
    let cumulativeScript: Partial<ScriptResponse> = {};
    let previousContext = "Initial State: Vehicle has just arrived at workshop.";

    console.log(`🚀 FLASH-ONLY Mode | ${sceneCount} scenes | ${totalBatches} batches (${BATCH_SIZE} scenes each)`);
    console.log(`⏱️ Timeout: ${TIMEOUT_PER_BATCH/1000}s per batch | Est. total: ${(totalBatches * TIMEOUT_PER_BATCH / 60000).toFixed(1)} minutes`);

    // --- BATCH GENERATION LOOP ---
    for (let batchIdx = 0; batchIdx < totalBatches; batchIdx++) {
      const startScene = batchIdx * BATCH_SIZE + 1;
      const endScene = Math.min((batchIdx + 1) * BATCH_SIZE, sceneCount);
      
      console.log(`⚡ Batch ${batchIdx + 1}/${totalBatches} → Scenes ${startScene}-${endScene}...`);

      const analysisContext = analysisData 
        ? `VEHICLE: ${analysisData.brand} ${analysisData.model} (${analysisData.year}). Lighting: ${analysisData.lightingMood}.`
        : "";

      const isFirstBatch = batchIdx === 0;

      const systemInstruction = `
        Role: Expert Automotive Film Director, Veo Prompt Engineer & Sound Designer.
        Task: Create detailed restoration video script (Batch ${batchIdx + 1} of ${totalBatches}).
        
        ${analysisContext}

        CURRENT BATCH: Generate Scenes ${startScene}-${endScene} ONLY.
        PREVIOUS CONTEXT: ${previousContext}
        TOTAL VIDEO SCENES: ${sceneCount}.

        STRICT SCENE ALLOCATION (Global Plan):
        1. Arrival (Scenes 1-${Math.floor(sceneCount * 0.1) || 1})
        2. Core Restoration (Scenes ${Math.floor(sceneCount * 0.1) + 1}-${Math.floor(sceneCount * 0.9)})
           - Disassembly → Restoration → Assembly
        3. Test Drive (Scenes ${Math.floor(sceneCount * 0.9) + 1}-${sceneCount})

        KEY REQUIREMENTS:
        - 'veoPromptEn/Vi': Narrative with **[CONTEXT]**, **[ACTION]**, **[AUDIO]**, **[END]**.
        - 'sfxDetails': Timeline (00:00 Sound...).
        - 'isTimelapse': true for long processes (sanding, painting, drying).
        - 'imageInputSource': Use REF_* tags or PREV_SCENE for continuity.
        
        OUTPUT: JSON only, no markdown.
      `;

      // ✅ OPTIMIZED SCHEMA (Only request global prompts in first batch)
      const schema: Schema = {
        type: Type.OBJECT,
        properties: {
          ...(isFirstBatch ? {
            titleEn: { type: Type.STRING },
            titleVi: { type: Type.STRING },
            mainCharacterPrompt: { type: Type.STRING },
            workshopPrompt: { type: Type.STRING },
            initialVehiclePrompt: { type: Type.STRING },
            finalVehiclePrompt: { type: Type.STRING },
            initialPartsEnginePrompt: { type: Type.STRING },
            finalPartsEnginePrompt: { type: Type.STRING },
            initialPartsFramePrompt: { type: Type.STRING },
            finalPartsFramePrompt: { type: Type.STRING },
            initialPartsBodyPrompt: { type: Type.STRING },
            finalPartsBodyPrompt: { type: Type.STRING },
            initialPartsInteriorPrompt: { type: Type.STRING },
            finalPartsInteriorPrompt: { type: Type.STRING }
          } : {}),
          scenes: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              properties: {
                sceneNumber: { type: Type.INTEGER },
                phaseEn: { type: Type.STRING },
                phaseVi: { type: Type.STRING },
                duration: { type: Type.STRING },
                audioDescriptionEn: { type: Type.STRING },
                audioDescriptionVi: { type: Type.STRING },
                sfxDetailsEn: { type: Type.STRING },
                sfxDetailsVi: { type: Type.STRING },
                toolsUsedEn: { type: Type.STRING },
                toolsUsedVi: { type: Type.STRING },
                technicalMethodEn: { type: Type.STRING },
                technicalMethodVi: { type: Type.STRING },
                veoPromptEn: { type: Type.STRING },
                veoPromptVi: { type: Type.STRING },
                isTimelapse: { type: Type.BOOLEAN },
                cameraMovementEn: { type: Type.STRING },
                cameraMovementVi: { type: Type.STRING },
                startFrame: {
                  type: Type.OBJECT,
                  properties: {
                    visualDescriptionEn: { type: Type.STRING },
                    visualDescriptionVi: { type: Type.STRING },
                    actionDetailsEn: { type: Type.STRING },
                    actionDetailsVi: { type: Type.STRING },
                    cameraAngleEn: { type: Type.STRING },
                    cameraAngleVi: { type: Type.STRING },
                    imagePrompt: { type: Type.STRING },
                    imageInputSource: { type: Type.STRING }
                  },
                  required: ["visualDescriptionEn", "visualDescriptionVi", "actionDetailsEn", "actionDetailsVi", "cameraAngleEn", "cameraAngleVi", "imagePrompt", "imageInputSource"]
                },
                endFrame: {
                  type: Type.OBJECT,
                  properties: {
                    visualDescriptionEn: { type: Type.STRING },
                    visualDescriptionVi: { type: Type.STRING },
                    imagePrompt: { type: Type.STRING }
                  },
                  required: ["visualDescriptionEn", "visualDescriptionVi", "imagePrompt"]
                }
              },
              required: ["sceneNumber", "phaseEn", "phaseVi", "duration", "veoPromptEn", "veoPromptVi", "isTimelapse", "startFrame", "endFrame"]
            }
          }
        },
        required: ["scenes"]
      };

      // ✅ API CALL WITH ADAPTIVE TIMEOUT
      const apiCall = ai.models.generateContent({
        model: MODEL,
        contents: `User Idea: "${idea}". Generate Batch ${batchIdx+1}: Scenes ${startScene}-${endScene}.`,
        config: {
          systemInstruction: systemInstruction,
          responseMimeType: "application/json",
          responseSchema: schema
        }
      });

      const response = await withTimeout(
        apiCall, 
        TIMEOUT_PER_BATCH, 
        `Flash batch ${batchIdx+1} timed out after ${TIMEOUT_PER_BATCH/1000}s`
      );

      if (!(response as GenerateContentResponse).text) {
        throw new Error(`Batch ${batchIdx + 1} returned no content`);
      }
      
      const batchData = JSON.parse((response as GenerateContentResponse).text!) as ScriptResponse;

      // Merge data
      if (isFirstBatch) {
        cumulativeScript = { ...batchData, scenes: [] };
      }
      
      if (batchData.scenes && batchData.scenes.length > 0) {
        allScenes = [...allScenes, ...batchData.scenes];
        const lastScene = batchData.scenes[batchData.scenes.length - 1];
        previousContext = `Scene ${lastScene.sceneNumber} ended. Phase: ${lastScene.phaseEn}. Status: ${lastScene.endFrame.visualDescriptionEn}. Next: Scene ${lastScene.sceneNumber + 1}.`;
      }
    }

    // Final assembly
    const finalResponse: ScriptResponse = {
      ...cumulativeScript as ScriptResponse,
      scenes: allScenes
    };
    
    finalResponse.scenes.sort((a, b) => a.sceneNumber - b.sceneNumber);

    console.log(`✅ Script complete! Generated ${finalResponse.scenes.length} scenes using Flash.`);
    return finalResponse;
  });
};

// --- IMAGE GENERATION (UNCHANGED) ---
export const generateSceneImage = async (prompt: string, aspectRatio: AspectRatio): Promise<string> => {
  return executeWithKeyRotation(async (ai) => {
    if (!prompt || prompt.trim() === "") throw new Error("Prompt is required");
    
    const response = await ai.models.generateContent({
      model: 'gemini-3-pro-image-preview',
      contents: { parts: [{ text: prompt }] },
      config: { imageConfig: { aspectRatio: aspectRatio as any, imageSize: "1K" } }
    });
    
    for (const part of response.candidates?.[0]?.content?.parts || []) {
      if (part.inlineData) return `data:${part.inlineData.mimeType};base64,${part.inlineData.data}`;
    }
    throw new Error("No image data returned");
  });
};

export const generateImageFromReference = async (base64Reference: string, prompt: string, aspectRatio: AspectRatio): Promise<string> => {
  return executeWithKeyRotation(async (ai) => {
    if (!prompt || prompt.trim() === "") throw new Error("Prompt is required");
    
    const base64Data = base64Reference.replace(/^data:image\/\w+;base64,/, "");
    const enhancedPrompt = `${prompt}. Ensure realistic scale and consistency with reference.`;

    const response = await ai.models.generateContent({
      model: 'gemini-3-pro-image-preview',
      contents: {
        parts: [
          { inlineData: { mimeType: 'image/png', data: base64Data } },
          { text: enhancedPrompt }
        ]
      },
      config: { imageConfig: { aspectRatio: aspectRatio as any, imageSize: "1K" } }
    });
    
    for (const part of response.candidates?.[0]?.content?.parts || []) {
      if (part.inlineData) return `data:${part.inlineData.mimeType};base64,${part.inlineData.data}`;
    }
    throw new Error("No image data returned");
  });
};

export const generateInitialVehicleFromUpload = async (imageBase64: string, aspectRatio: AspectRatio): Promise<string> => {
  return executeWithKeyRotation(async (ai) => {
    const base64Data = imageBase64.replace(/^data:image\/\w+;base64,/, "");
    const prompt = `Transform to restoration project photo. Aspect ratio ${aspectRatio}. Make OLD, RUSTY, DUSTY. Keep brand/model identical. Simple background.`;
    
    const response = await ai.models.generateContent({
      model: 'gemini-3-pro-image-preview',
      contents: {
        parts: [
          { inlineData: { mimeType: 'image/png', data: base64Data } },
          { text: prompt }
        ]
      },
      config: { imageConfig: { aspectRatio: aspectRatio as any, imageSize: "1K" } }
    });
    
    for (const part of response.candidates?.[0]?.content?.parts || []) {
      if (part.inlineData) return `data:${part.inlineData.mimeType};base64,${part.inlineData.data}`;
    }
    throw new Error("Failed to process uploaded image");
  });
};

export const editGeneratedImage = async (base64Image: string, editPrompt: string, aspectRatio: AspectRatio): Promise<string> => {
  return generateImageFromReference(base64Image, editPrompt, aspectRatio);
};