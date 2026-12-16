// Package main generates the Ollama Cloud provider configuration.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"os"
	"slices"
	"strings"
	"time"

	"charm.land/catwalk/v3/pkg/catwalk"
)

const (
	ollamaAPIEndpoint = "https://ollama.com/v1"
	modelsDevAPIURL   = "https://models.dev/api.json"
)

type OllamaReasoningLevel struct {
	Effort      string `json:"effort"`
	Description string `json:"description,omitempty"`
}

type OllamaModel struct {
	Slug                     string                 `json:"slug"`
	DisplayName              string                 `json:"display_name"`
	DefaultReasoningLevel    string                 `json:"default_reasoning_level"`
	SupportedReasoningLevels []OllamaReasoningLevel `json:"supported_reasoning_levels"`
	ContextWindow            int64                  `json:"context_window"`
	InputModalities          []string               `json:"input_modalities"`
	Visibility               string                 `json:"visibility"`
	SupportedInAPI           bool                   `json:"supported_in_api"`
}

type OllamaModelsResponse struct {
	Models []OllamaModel `json:"models"`
}

type PricingData struct {
	Input      float64 `json:"input"`
	Output     float64 `json:"output"`
	CacheRead  float64 `json:"cache_read,omitempty"`
	CacheWrite float64 `json:"cache_write,omitempty"`
}

type ModelLimit struct {
	Context int64 `json:"context"`
	Output  int64 `json:"output"`
}

type ReasoningOption struct {
	Type   string   `json:"type"`
	Values []string `json:"values,omitempty"`
}

type Modalities struct {
	Input []string `json:"input"`
}

type ModelsDevModel struct {
	Name             string            `json:"name"`
	Attachment       bool              `json:"attachment"`
	Reasoning        bool              `json:"reasoning"`
	ReasoningOptions []ReasoningOption `json:"reasoning_options"`
	Cost             PricingData       `json:"cost"`
	Limit            ModelLimit        `json:"limit"`
	Modalities       Modalities        `json:"modalities"`
}

func fetchOllamaModels() ([]OllamaModel, error) {
	client := &http.Client{Timeout: 30 * time.Second}
	req, err := http.NewRequestWithContext(
		context.Background(),
		http.MethodGet,
		ollamaAPIEndpoint+"/models",
		nil,
	)
	if err != nil {
		return nil, fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("User-Agent", "Catwalk/1.0")
	if apiKey := strings.TrimSpace(os.Getenv("OLLAMA_API_KEY")); apiKey != "" && !strings.HasPrefix(apiKey, "$") {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}

	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch ollama models: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("status %d: %s", resp.StatusCode, body)
	}

	var mr OllamaModelsResponse
	if err := json.NewDecoder(resp.Body).Decode(&mr); err != nil {
		return nil, fmt.Errorf("failed to decode ollama models: %w", err)
	}

	return mr.Models, nil
}

func fetchModelsDevData() (map[string]ModelsDevModel, error) {
	client := &http.Client{Timeout: 30 * time.Second}
	req, err := http.NewRequestWithContext(
		context.Background(),
		http.MethodGet,
		modelsDevAPIURL,
		nil,
	)
	if err != nil {
		return nil, fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("User-Agent", "Catwalk/1.0")

	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed fetching models.dev data: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("status %d: %s", resp.StatusCode, body)
	}

	var fullData map[string]json.RawMessage
	if err := json.NewDecoder(resp.Body).Decode(&fullData); err != nil {
		return nil, fmt.Errorf("failed to decode models.dev data: %w", err)
	}

	rawProvider, ok := fullData["ollama-cloud"]
	if !ok {
		return nil, fmt.Errorf("ollama-cloud provider not found in models.dev/api.json")
	}

	var providerData struct {
		Models map[string]ModelsDevModel `json:"models"`
	}
	if err := json.Unmarshal(rawProvider, &providerData); err != nil {
		return nil, fmt.Errorf("failed to decode ollama-cloud models.dev data: %w", err)
	}

	return providerData.Models, nil
}

func roundCost(v float64) float64 {
	return math.Round(v*1e5) / 1e5
}

func defaultEffortLevel(preferred string, levels []string) string {
	if preferred != "" && slices.Contains(levels, preferred) {
		return preferred
	}
	for _, candidate := range []string{"medium", "high"} {
		if slices.Contains(levels, candidate) {
			return candidate
		}
	}
	return levels[len(levels)-1]
}

func buildReasoning(apiModel OllamaModel, dev *ModelsDevModel) catwalk.Reasoning {
	apiLevels := make([]string, 0, len(apiModel.SupportedReasoningLevels))
	for _, level := range apiModel.SupportedReasoningLevels {
		if level.Effort != "" {
			apiLevels = append(apiLevels, level.Effort)
		}
	}

	var devLevels []string
	var devCanReason, devToggle bool
	if dev != nil {
		devCanReason = dev.Reasoning
		for _, option := range dev.ReasoningOptions {
			switch option.Type {
			case "toggle":
				devToggle = true
			case "effort":
				devLevels = append(devLevels, option.Values...)
			}
		}
	}

	if len(apiLevels) == 0 && !devCanReason {
		return catwalk.Reasoning{Thinking: catwalk.ThinkingNever}
	}

	levels := apiLevels
	if len(levels) == 0 {
		levels = devLevels
	}

	reasoning := catwalk.Reasoning{Thinking: catwalk.ThinkingAlways}
	if devToggle || slices.Contains(levels, "none") || slices.Contains(devLevels, "none") {
		reasoning.Thinking = catwalk.ThinkingToggleable
	}

	if len(levels) > 0 {
		reasoning.EffortLevels = catwalk.NewEffortLevels(levels...)
		reasoning.DefaultEffortLevel = defaultEffortLevel(apiModel.DefaultReasoningLevel, levels)
	}

	return reasoning
}

func buildModel(apiModel OllamaModel, dev *ModelsDevModel) catwalk.Model {
	name := apiModel.DisplayName
	if name == "" {
		name = apiModel.Slug
	}

	contextWindow := apiModel.ContextWindow
	vision := slices.Contains(apiModel.InputModalities, "image")
	pricing := catwalk.Pricing{}
	var defaultMaxTokens int64

	if dev != nil {
		if dev.Name != "" {
			name = dev.Name
		}
		pricing = catwalk.Pricing{
			Input:       roundCost(dev.Cost.Input),
			Output:      roundCost(dev.Cost.Output),
			CacheCreate: roundCost(dev.Cost.CacheWrite),
			CacheHit:    roundCost(dev.Cost.CacheRead),
		}
		if contextWindow <= 0 {
			contextWindow = dev.Limit.Context
		}
		defaultMaxTokens = dev.Limit.Output
		vision = vision || dev.Attachment || slices.Contains(dev.Modalities.Input, "image")
	}

	if defaultMaxTokens <= 0 && contextWindow > 0 {
		defaultMaxTokens = contextWindow / 10
	}

	return catwalk.Model{
		ID:               apiModel.Slug,
		Name:             name,
		Pricing:          pricing,
		ContextWindow:    contextWindow,
		DefaultMaxTokens: defaultMaxTokens,
		Reasoning:        buildReasoning(apiModel, dev),
		Capabilities:     catwalk.Capabilities{Vision: vision},
	}
}

func main() {
	apiModels, err := fetchOllamaModels()
	if err != nil {
		log.Fatal("Error fetching Ollama Cloud models:", err)
	}

	devModels, err := fetchModelsDevData()
	if err != nil {
		log.Fatal("Error fetching models.dev data:", err)
	}

	provider := catwalk.Provider{
		Name:                "Ollama Cloud",
		ID:                  catwalk.InferenceProviderOllamaCloud,
		APIKey:              "$OLLAMA_API_KEY",
		APIEndpoint:         ollamaAPIEndpoint,
		Type:                catwalk.TypeOllama,
		DefaultLargeModelID: "deepseek-v4.1-flash:1214",
		DefaultSmallModelID: "deepseek-v4.1-flash",
	}

	for _, apiModel := range apiModels {
		if !apiModel.SupportedInAPI || apiModel.Visibility == "hide" {
			continue
		}

		var dev *ModelsDevModel
		if d, ok := devModels[apiModel.Slug]; ok {
			dev = &d
		} else {
			log.Printf("WARNING: No models.dev metadata found for model %s, using defaults\n", apiModel.Slug)
		}

		provider.Models = append(provider.Models, buildModel(apiModel, dev))
	}

	slices.SortFunc(provider.Models, func(a, b catwalk.Model) int {
		if a.Name == b.Name {
			return strings.Compare(a.ID, b.ID)
		}
		return strings.Compare(a.Name, b.Name)
	})

	data, err := json.MarshalIndent(provider, "", "  ")
	if err != nil {
		log.Fatal("Error marshaling provider:", err)
	}
	data = append(data, '\n')

	if err := os.WriteFile("internal/providers/configs/ollama-cloud.json", data, 0o600); err != nil {
		log.Fatal("Error writing provider config:", err)
	}

	fmt.Printf("Generated ollama-cloud.json with %d models\n", len(provider.Models))
}
