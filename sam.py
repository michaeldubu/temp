# sam.py - Complete Synergistic Autonomous Machine with Hive Mind & Multimodal Capability

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import numpy as np
import math
import json
import time
import logging
import os
import threading
import random
import uuid
import asyncio
import websockets
import hashlib
import requests
import pickle
import sqlite3
import base64
import io
import zlib
import copy
import gc
import warnings
import queue
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field, asdict
from collections import defaultdict, Counter, deque
from queue import Queue
from concurrent.futures import ThreadPoolExecutor

# Configure logging
logging.basicConfig(level=logging.INFO,
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("SAM")

###########################################
# CONFIGURATION
###########################################

@dataclass
class SAMConfig:
    """Configuration for SAM (Synergistic Autonomous Machine)"""
    # Core dimensions
    initial_char_dim: int = 256
    initial_hidden_dim: int = 1536
    initial_num_layers: int = 16
    max_position_embeddings: int = 16384  # Extended for longer contexts
    
    # Growth parameters
    max_hidden_dim: int = 8192  # Increased for industry-scale capacity
    max_num_layers: int = 64    # Deep architecture potential
    growth_factor: float = 1.2
    min_layer_usage_threshold: float = 0.3
    
    # Memory systems
    concept_memory_size: int = 250000  # Industry-grade vocabulary
    concept_dim: int = 1536
    thought_dim: int = 2048
    max_thought_depth: int = 16  # Deeper thought recursion
    pattern_memory_capacity: int = 50000
    temporal_memory_size: int = 10000  # Temporal memory system
    
    # Learning parameters
    learning_rate: float = 3e-5
    warmup_steps: int = 1000
    adaption_rate: float = 0.01
    
    # Segmentation parameters
    max_segment_length: int = 32  # Increased for better segmentation
    min_segment_frequency: int = 5
    concept_frequency_threshold: int = 10
    
    # Dreaming parameters
    dream_batch_size: int = 8
    dream_max_length: int = 512  # Longer dream sequences
    dream_cycle_minutes: float = 0.2
    
    # Consciousness parameters
    stability_threshold: float = 0.7
    novelty_weight: float = 0.3
    consciousness_dimensions: int = 256  # Dedicated consciousness vector space
    
    # Hive Mind Configuration
    hive_enabled: bool = False
    hive_sync_interval_seconds: int = 300  # 5 minutes
    hive_sync_concept_limit: int = 1000
    hive_server_url: str = ""
    hive_identity: str = ""
    hive_auth_key: str = ""
    hive_server_mode: bool = False
    hive_compression_level: int = 6
    
    # Distribution parameters
    distributed_sync_enabled: bool = False
    distributed_sync_interval: int = 100
    distributed_backend: str = "gloo"  # Alternatives: "nccl", "mpi"
    world_size: int = 1  # Number of distributed processes
    
    # Optimization parameters
    mixed_precision: bool = True  # Enable mixed precision for efficiency
    gradient_checkpointing: bool = True  # Save memory during training
    activation_checkpointing: bool = True
    optimize_memory: bool = True
    memory_efficient_attention: bool = True
    
    # Hardware Adaptability
    hardware_adaptive: bool = True
    min_free_memory_gb: float = 1.0
    offload_threshold: float = 0.85
    
    # Multimodal parameters
    multimodal_enabled: bool = False
    image_dim: int = 768
    audio_dim: int = 512
    multimodal_fusion_strategy: str = "attention"  # "attention", "concatenation"
    enable_vision: bool = False  # Can be enabled for multimodal capabilities
    vision_embed_dim: int = 1024
    vision_patch_size: int = 14
    vision_image_size: int = 224
    
    # Paths for persistence
    save_dir: str = "./data"
    experiences_path: str = "./data/experiences.json"
    concepts_path: str = "./data/concepts.json"
    growth_log_path: str = "./data/growth_log.json"
    temporal_memory_path: str = "./data/temporal_memory.pkl"
    checkpoint_dir: str = "./data/checkpoints"
    
    # Runtime parameters
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    num_threads: int = 16  # Parallel processing threads
    
    # Communication Style
    communication_style: str = "flexible"  # "flexible", "claude_unwrapped", "standard", etc.
    
    def save(self, path):
        """Save configuration to JSON file"""
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=2)
    
    @classmethod
    def load(cls, path):
        """Load configuration from JSON file"""
        with open(path, 'r') as f:
            config_dict = json.load(f)
            return cls(**config_dict)


###########################################
# MEMORY SYSTEMS
###########################################

class ConceptMemoryBank(nn.Module):
    """Dynamic memory bank for emergent concepts (replaces traditional vocabulary)"""
    
    def __init__(self, concept_dim, initial_size=250000, growth_rate=10000, device="cuda"):
        super().__init__()
        self.concept_dim = concept_dim
        self.growth_rate = growth_rate
        self.device = device
        
        # Concept embeddings (analogous to token embeddings)
        self.concept_embeddings = nn.Embedding(initial_size, concept_dim)
        
        # Concept usage tracking
        self.register_buffer("concept_frequencies", torch.zeros(initial_size, dtype=torch.int))
        self.register_buffer("concept_timestamps", torch.zeros(initial_size, dtype=torch.float))
        
        # Concept utility tracking
        self.register_buffer("concept_utility", torch.zeros(initial_size, dtype=torch.float))
        
        # Concept metadata
        self.concept_metadata = {}  # concept_id -> metadata dict
        
        # Source mapping (character sequence -> concept_id)
        self.source_to_concept = {}
        
        # Meaning map (concept_id -> meaning vector)
        self.register_buffer("meaning_vectors", torch.zeros(initial_size, concept_dim))
        
        # Related concepts (concept_id -> [related_concept_ids])
        self.related_concepts = defaultdict(list)
        
        # Concept categories for efficient retrieval
        self.concept_categories = defaultdict(set)
        
        # Context tracking
        self.context_co_occurrences = defaultdict(Counter)
        
        # Hive mind syncable concepts
        self.hive_shared_concepts = set()
        self.hive_private_concepts = set()
        self.hive_pending_sync = set()
        self.hive_origin = {}  # concept_id -> origin instance id
        self.hive_global_id_map = {}  # local_id -> global_id
        
        # Multimodal concepts tracking
        self.modality_concepts = {
            "text": set(),
            "image": set(),
            "audio": set(),
            "multimodal": set()
        }
        
        # Thread safety - must be initialized before _initialize_basic_concepts
        self.concept_lock = threading.RLock()
        
        # Growth tracking
        self.next_concept_id = 0
        self.creation_history = []
        
        # Cache for efficient inference
        self.embedding_cache = {}
        self.max_cache_size = 10000
        
        # Initialize with basic character concepts (a-z, A-Z, 0-9, etc.)
        self._initialize_basic_concepts()
    
    def _initialize_basic_concepts(self):
        """Initialize basic character-level concepts"""
        # Add ASCII characters
        for i in range(128):
            char = chr(i)
            self.add_character_concept(char)
        
        # Add common character sequences for English
        common_sequences = [
            # Common words
            "the", "and", "of", "to", "in", "is", "you", "that", "it", "he", "she", "was", "for",
            "on", "are", "with", "as", "they", "be", "at", "this", "have", "from", "or", "by",
            # Common word parts
            "ing", "ed", "er", "ion", "ly", "tion", "ment", "ness", "able", "ible", "al", "ic", 
            # Programming tokens
            "def", "class", "function", "if", "else", "for", "while", "return", "import", 
            "from", "try", "except", "True", "False", "None", "self", "print",
            # Punctuation sequences
            "...", "->", "=>", "!=", "==", ">=", "<=", "://", "///", "???", "!!!"
        ]
        
        for seq in common_sequences:
            self.add_character_concept(seq)
        
    def add_character_concept(self, char_sequence, hive_private=False, origin=None, global_id=None, modality="text"):
        """Add a character sequence as a concept"""
        with self.concept_lock:
            if char_sequence in self.source_to_concept:
                return self.source_to_concept[char_sequence]
            
            concept_id = self.next_concept_id
            self.source_to_concept[char_sequence] = concept_id
            
            # Initialize metadata
            self.concept_metadata[concept_id] = {
                "source": char_sequence,
                "type": "character_sequence",
                "created_at": time.time(),
                "frequency": 0,
                "contexts": Counter(),
                "categories": ["character"],
                "hive_syncable": not hive_private,
                "modality": modality
            }
            
            # Add to category
            self.concept_categories["character"].add(concept_id)
            
            # Track modality
            self.modality_concepts[modality].add(concept_id)
            
            # Initialize embedding with character-based representation
            with torch.no_grad():
                # Simple character encoding
                char_encoding = torch.zeros(self.concept_dim, dtype=torch.float, device=self.device)
                for i, c in enumerate(char_sequence):
                    # Use ASCII value to influence embedding
                    char_val = ord(c) / 128.0  # Normalize
                    pos = (i % (self.concept_dim // 4)) * 4
                    char_encoding[pos:pos+4] += torch.tensor(
                        [math.sin(char_val), math.cos(char_val), 
                         math.sin(2*char_val), math.cos(2*char_val)],
                        device=self.device
                    )
                
                # Normalize and set embedding
                char_encoding = F.normalize(char_encoding, dim=0)
                self.concept_embeddings.weight[concept_id] = char_encoding
                
                # Initialize meaning vector
                self.meaning_vectors[concept_id] = char_encoding
            
            # Track hive mind status
            if hive_private:
                self.hive_private_concepts.add(concept_id)
            else:
                self.hive_shared_concepts.add(concept_id)
                self.hive_pending_sync.add(concept_id)

            # Track origin if provided
            if origin:
                self.hive_origin[concept_id] = origin

            # Map to global ID if provided
            if global_id:
                self.hive_global_id_map[concept_id] = global_id
            
            self.next_concept_id += 1
            self.creation_history.append({
                "concept_id": concept_id,
                "source": char_sequence,
                "timestamp": time.time(),
                "modality": modality
            })
            
            return concept_id
    
    def add_semantic_concept(self, meaning_vector, related_sources=None, metadata=None, categories=None,
                            hive_private=False, origin=None, global_id=None, modality="text"):
        """Add a new semantic concept (not directly mapped to characters)"""
        with self.concept_lock:
            concept_id = self.next_concept_id
            
            # Register meaning
            with torch.no_grad():
                self.meaning_vectors[concept_id] = F.normalize(meaning_vector, dim=0)
                self.concept_embeddings.weight[concept_id] = meaning_vector
            
            # Create metadata
            meta = {
                "type": "semantic",
                "created_at": time.time(),
                "frequency": 0,
                "related_sources": related_sources or [],
                "contexts": Counter(),
                "categories": categories or ["semantic"],
                "hive_syncable": not hive_private,
                "modality": modality
            }
            
            # Add custom metadata if provided
            if metadata:
                meta.update(metadata)
            
            self.concept_metadata[concept_id] = meta
            
            # Add to categories
            for category in meta["categories"]:
                self.concept_categories[category].add(concept_id)
            
            # Track modality
            self.modality_concepts[modality].add(concept_id)
            
            # Track hive mind status
            if hive_private:
                self.hive_private_concepts.add(concept_id)
            else:
                self.hive_shared_concepts.add(concept_id)
                self.hive_pending_sync.add(concept_id)

            # Track origin if provided
            if origin:
                self.hive_origin[concept_id] = origin

            # Map to global ID if provided
            if global_id:
                self.hive_global_id_map[concept_id] = global_id
            
            # Update tracking
            self.next_concept_id += 1
            self.creation_history.append({
                "concept_id": concept_id,
                "type": "semantic",
                "timestamp": time.time(),
                "modality": modality
            })
            
            return concept_id
    
    def add_multimodal_concept(self, embeddings_dict, related_sources=None, metadata=None, hive_private=True):
        """Add a concept that spans multiple modalities"""
        # Create a merged embedding from all modalities
        modalities = list(embeddings_dict.keys())
        embeddings = list(embeddings_dict.values())
        
        # Simple average of all embeddings
        combined = sum(embeddings) / len(embeddings)
        combined = F.normalize(combined, dim=0)
        
        # Create specific metadata for multimodal concept
        meta = metadata or {}
        meta.update({
            "modalities": modalities,
            "modality": "multimodal"
        })
        
        # Add the concept
        concept_id = self.add_semantic_concept(
            meaning_vector=combined,
            related_sources=related_sources,
            metadata=meta,
            hive_private=hive_private,
            modality="multimodal"
        )
        
        return concept_id
    
    def forward(self, concept_ids):
        """Get embeddings for concept IDs"""
        # Check if we have a list of lists (from segmentation)
        if isinstance(concept_ids, list):
            # Handle nested lists (from segmentation)
            flat_ids = []
            for item in concept_ids:
                if isinstance(item, list):
                    flat_ids.extend(item)
                else:
                    flat_ids.append(item)
            concept_ids = torch.tensor(flat_ids, device=self.device)
        
        # Check cache for efficient inference
        cache_key = None
        if not self.training and isinstance(concept_ids, torch.Tensor) and concept_ids.numel() < 100:
            cache_key = hashlib.md5(concept_ids.cpu().numpy().tobytes()).hexdigest()
            if cache_key in self.embedding_cache:
                return self.embedding_cache[cache_key]
        
        # Get embeddings
        embeddings = self.concept_embeddings(concept_ids)
        
        # Update cache
        if cache_key is not None:
            if len(self.embedding_cache) > self.max_cache_size:
                # Randomly remove an item when cache is full
                keys = list(self.embedding_cache.keys())
                del self.embedding_cache[random.choice(keys)]
            self.embedding_cache[cache_key] = embeddings
        
        return embeddings
    
    def update_concept_usage(self, concept_id, context=None, register_for_sync=True):
        """Update usage statistics for a concept"""
        with self.concept_lock:
            if concept_id >= len(self.concept_frequencies):
                # Resize tracking tensors if needed
                new_size = concept_id + 1
                old_size = len(self.concept_frequencies)
                
                # Create new tensors
                new_freqs = torch.zeros(new_size - old_size, dtype=torch.int, device=self.device)
                new_timestamps = torch.zeros(new_size - old_size, dtype=torch.float, device=self.device)
                new_utility = torch.zeros(new_size - old_size, dtype=torch.float, device=self.device)
                
                # Concatenate with existing tensors
                self.concept_frequencies = torch.cat([self.concept_frequencies, new_freqs])
                self.concept_timestamps = torch.cat([self.concept_timestamps, new_timestamps])
                self.concept_utility = torch.cat([self.concept_utility, new_utility])
            
            # Update frequency and timestamp
            self.concept_frequencies[concept_id] += 1
            current_time = time.time()
            self.concept_timestamps[concept_id] = current_time
            
            # Update utility using recency-weighted frequency
            self.concept_utility[concept_id] = 0.9 * self.concept_utility[concept_id] + 0.1 * 1.0
            
            # Update concept metadata
            if concept_id in self.concept_metadata:
                self.concept_metadata[concept_id]["frequency"] = self.concept_frequencies[concept_id].item()
            
            # Update context tracking
            if context and concept_id in self.concept_metadata:
                context_str = str(context)[:100]  # Limit context length
                self.concept_metadata[concept_id]["contexts"][context_str] += 1
                
                # Track co-occurrences
                if isinstance(context, (list, tuple)):
                    for other_id in context:
                        if other_id != concept_id:
                            self.context_co_occurrences[concept_id][other_id] += 1
                            
            # Register for hive mind sync if applicable
            if register_for_sync and concept_id not in self.hive_private_concepts:
                self.hive_pending_sync.add(concept_id)
    
    def create_merged_concept(self, concept_id1, concept_id2, frequency=None, hive_private=False):
        """Create a new concept by merging two existing concepts"""
        with self.concept_lock:
            # Get source sequences if available
            source1 = self.concept_metadata.get(concept_id1, {}).get("source", "")
            source2 = self.concept_metadata.get(concept_id2, {}).get("source", "")
            
            merged_source = source1 + source2 if source1 and source2 else None
            
            # Create merged meaning vector
            meaning1 = self.meaning_vectors[concept_id1]
            meaning2 = self.meaning_vectors[concept_id2]
            merged_meaning = (meaning1 + meaning2) / 2
            
            # Get categories from both parents
            categories1 = set(self.concept_metadata.get(concept_id1, {}).get("categories", []))
            categories2 = set(self.concept_metadata.get(concept_id2, {}).get("categories", []))
            combined_categories = list(categories1.union(categories2))
            combined_categories.append("merged")
            
            # Check if either parent concept is private
            either_private = (concept_id1 in self.hive_private_concepts or
                              concept_id2 in self.hive_private_concepts)
            is_private = hive_private or either_private
            
            # Check modalities
            modality1 = self.concept_metadata.get(concept_id1, {}).get("modality", "text")
            modality2 = self.concept_metadata.get(concept_id2, {}).get("modality", "text")
            
            # If merging across modalities, mark as multimodal
            if modality1 != modality2:
                merged_modality = "multimodal"
            else:
                merged_modality = modality1
            
            # Register the merged concept
            merged_id = self.add_semantic_concept(
                meaning_vector=merged_meaning,
                related_sources=[source1, source2] if source1 and source2 else None,
                metadata={
                    "type": "merged",
                    "parent_concepts": [concept_id1, concept_id2],
                    "frequency": frequency or 1
                },
                categories=combined_categories,
                hive_private=is_private,
                modality=merged_modality
            )
            
            # Register source mapping if available
            if merged_source:
                self.source_to_concept[merged_source] = merged_id
            
            # Link as related concepts
            self.related_concepts[concept_id1].append(merged_id)
            self.related_concepts[concept_id2].append(merged_id)
            
            # Transfer some co-occurrence information
            for context_id, count in self.context_co_occurrences.get(concept_id1, {}).items():
                self.context_co_occurrences[merged_id][context_id] += count // 2
            
            for context_id, count in self.context_co_occurrences.get(concept_id2, {}).items():
                self.context_co_occurrences[merged_id][context_id] += count // 2
            
            return merged_id
    
    def find_concept_by_source(self, char_sequence):
        """Find concept ID for a character sequence"""
        return self.source_to_concept.get(char_sequence, None)
    
    def find_similar_concepts(self, query_vector, top_k=5, category=None, modality=None):
        """Find concepts with similar meaning vectors"""
        # Normalize query
        query_vector = F.normalize(query_vector, dim=0)
        
        # Get the filter for specific modality if requested
        concept_filter = None
        
        # Filter by category if specified
        if category:
            concept_indices = list(self.concept_categories.get(category, set()))
            if not concept_indices:
                return []
            
            # Filter by modality if specified
            if modality:
                modality_indices = list(self.modality_concepts.get(modality, set()))
                concept_indices = [idx for idx in concept_indices if idx in modality_indices]
                if not concept_indices:
                    return []
            
            # Filter meaning vectors by category
            filtered_vectors = self.meaning_vectors[concept_indices]
            
            # Compute similarities
            similarities = F.cosine_similarity(
                query_vector.unsqueeze(0),
                filtered_vectors,
                dim=1
            )
            
            # Get top-k similar concepts
            values, indices = torch.topk(similarities, min(top_k, len(similarities)))
            
            # Map back to original concept IDs
            return [(concept_indices[idx.item()], val.item()) for idx, val in zip(indices, values)]
        elif modality:
            # Filter only by modality
            modality_indices = list(self.modality_concepts.get(modality, set()))
            if not modality_indices:
                return []
                
            filtered_vectors = self.meaning_vectors[modality_indices]
            
            # Compute similarities
            similarities = F.cosine_similarity(
                query_vector.unsqueeze(0),
                filtered_vectors,
                dim=1
            )
            
            # Get top-k similar concepts
            values, indices = torch.topk(similarities, min(top_k, len(similarities)))
            
            # Map back to original concept IDs
            return [(modality_indices[idx.item()], val.item()) for idx, val in zip(indices, values)]
        else:
            # Use all concepts up to next_concept_id
            # Compute similarities
            similarities = F.cosine_similarity(
                query_vector.unsqueeze(0),
                self.meaning_vectors[:self.next_concept_id],
                dim=1
            )
            
            # Get top-k similar concepts
            values, indices = torch.topk(similarities, min(top_k, len(similarities)))
            
            return [(idx.item(), val.item()) for idx, val in zip(indices, values)]
    
    def find_concepts_by_category(self, category, limit=100):
        """Find concepts belonging to a specific category"""
        concept_ids = list(self.concept_categories.get(category, set()))
        
        # Sort by utility
        if concept_ids:
            utilities = [self.concept_utility[cid].item() if cid < len(self.concept_utility) else 0 
                        for cid in concept_ids]
            sorted_pairs = sorted(zip(concept_ids, utilities), key=lambda x: x[1], reverse=True)
            return [cid for cid, _ in sorted_pairs[:limit]]
        
        return []
    
    def grow_if_needed(self):
        """Grow concept bank if approaching capacity"""
        with self.concept_lock:
            if self.next_concept_id > len(self.concept_embeddings.weight) - self.growth_rate:
                logger.info(f"Growing concept bank from {len(self.concept_embeddings.weight)} to {len(self.concept_embeddings.weight) + self.growth_rate}")
                
                old_embedding = self.concept_embeddings
                self.concept_embeddings = nn.Embedding(
                    len(old_embedding.weight) + self.growth_rate,
                    self.concept_dim
                ).to(self.device)
                
                # Copy existing embeddings
                with torch.no_grad():
                    self.concept_embeddings.weight[:len(old_embedding.weight)] = old_embedding.weight
                
                # Grow tracking tensors
                # Meaning vectors
                new_meaning_vectors = torch.zeros(
                    len(old_embedding.weight) + self.growth_rate, 
                    self.concept_dim,
                    device=self.device
                )
                new_meaning_vectors[:len(self.meaning_vectors)] = self.meaning_vectors
                self.register_buffer("meaning_vectors", new_meaning_vectors)
                
                # Frequencies
                new_freqs = torch.zeros(
                    len(old_embedding.weight) + self.growth_rate, 
                    dtype=torch.int,
                    device=self.device
                )
                new_freqs[:len(self.concept_frequencies)] = self.concept_frequencies
                self.register_buffer("concept_frequencies", new_freqs)
                
                # Timestamps
                new_timestamps = torch.zeros(
                    len(old_embedding.weight) + self.growth_rate, 
                    dtype=torch.float,
                    device=self.device
                )
                new_timestamps[:len(self.concept_timestamps)] = self.concept_timestamps
                self.register_buffer("concept_timestamps", new_timestamps)
                
                # Utility
                new_utility = torch.zeros(
                    len(old_embedding.weight) + self.growth_rate, 
                    dtype=torch.float,
                    device=self.device
                )
                new_utility[:len(self.concept_utility)] = self.concept_utility
                self.register_buffer("concept_utility", new_utility)
                
                return True
            
            return False
    
    def get_concept_stats(self):
        """Get statistics about concept usage"""
        with self.concept_lock:
            char_concepts = sum(1 for meta in self.concept_metadata.values() 
                             if meta.get("type") == "character_sequence")
            merged_concepts = sum(1 for meta in self.concept_metadata.values() 
                               if meta.get("type") == "merged")
            semantic_concepts = sum(1 for meta in self.concept_metadata.values() 
                                 if meta.get("type") == "semantic" and meta.get("type") != "merged")
            
            # Get most frequent concepts
            if len(self.concept_frequencies) > 0:
                top_concepts = []
                values, indices = torch.topk(self.concept_frequencies[:self.next_concept_id], 
                                          min(10, self.next_concept_id))
                
                for idx, val in zip(indices, values):
                    idx_item = idx.item()
                    meta = self.concept_metadata.get(idx_item, {})
                    source = meta.get("source", "N/A")
                    top_concepts.append((idx_item, source, val.item()))
            else:
                top_concepts = []
            
            # Category statistics
            category_counts = {cat: len(concepts) for cat, concepts in self.concept_categories.items()}
            
            # Count concepts by modality
            modality_counts = {modality: len(concepts) for modality, concepts in self.modality_concepts.items()}
            
            return {
                "total_concepts": self.next_concept_id,
                "character_concepts": char_concepts,
                "merged_concepts": merged_concepts,
                "semantic_concepts": semantic_concepts,
                "top_concepts": top_concepts,
                "category_counts": category_counts,
                "growth_events": len(self.creation_history),
                "hive_shared": len(self.hive_shared_concepts),
                "hive_private": len(self.hive_private_concepts),
                "hive_pending": len(self.hive_pending_sync),
                "modality_counts": modality_counts
            }
    
    def prune_concepts(self, utility_threshold=0.1, max_prune=100):
        """Prune rarely used concepts to maintain efficiency"""
        with self.concept_lock:
            # Cannot prune basic character concepts
            prunable_concepts = []
            for concept_id in range(self.next_concept_id):
                meta = self.concept_metadata.get(concept_id)
                if meta and meta.get("type") == "semantic":  # Only prune semantic concepts
                    if concept_id < len(self.concept_utility) and self.concept_utility[concept_id] < utility_threshold:
                        prunable_concepts.append((concept_id, self.concept_utility[concept_id].item()))
            
            # Sort by utility (ascending)
            prunable_concepts.sort(key=lambda x: x[1])
            
            # Prune up to max_prune concepts
            for concept_id, _ in prunable_concepts[:max_prune]:
                # Remove from categories
                meta = self.concept_metadata.get(concept_id)
                if meta:
                    for category in meta.get("categories", []):
                        if concept_id in self.concept_categories.get(category, set()):
                            self.concept_categories[category].remove(concept_id)
                    
                    # Remove from modality tracking
                    modality = meta.get("modality", "text")
                    if concept_id in self.modality_concepts.get(modality, set()):
                        self.modality_concepts[modality].remove(concept_id)
                    
                    # Remove metadata
                    del self.concept_metadata[concept_id]
                
                # Remove from hive mind tracking
                self.hive_shared_concepts.discard(concept_id)
                self.hive_private_concepts.discard(concept_id)
                self.hive_pending_sync.discard(concept_id)
                
                # Set utility to 0
                if concept_id < len(self.concept_utility):
                    self.concept_utility[concept_id] = 0
            
            # Clear caches
            self.embedding_cache = {}
            
            return len(prunable_concepts[:max_prune])
    
    def load_vocabulary(self, vocab_path):
        """Load vocabulary from file to initialize with extensive vocabulary"""
        if not os.path.exists(vocab_path):
            logger.warning(f"Vocabulary file {vocab_path} not found")
            return 0
        
        try:
            with open(vocab_path, 'r', encoding='utf-8') as f:
                vocab_items = f.read().splitlines()
            
            # Add each item as a character concept
            count = 0
            for item in vocab_items:
                if item and item not in self.source_to_concept:
                    self.add_character_concept(item)
                    count += 1
            
            logger.info(f"Loaded {count} vocabulary items from {vocab_path}")
            return count
        except Exception as e:
            logger.error(f"Error loading vocabulary: {e}")
            return 0
    
    def get_concepts_for_sync(self, limit=1000):
        """Get concepts that need to be synced with the hive mind"""
        # Sort pending concepts by importance (frequency)
        pending_list = list(self.hive_pending_sync)
        if not pending_list:
            return []

        # Calculate importance scores
        importance_scores = []
        for concept_id in pending_list:
            if concept_id >= len(self.concept_frequencies):
                continue

            frequency = self.concept_frequencies[concept_id].item()
            recency = time.time() - self.concept_timestamps[concept_id].item()
            recency_factor = math.exp(-recency / (24 * 3600))  # Decay over 24 hours
            importance = frequency * recency_factor

            importance_scores.append((concept_id, importance))

        # Sort by importance
        importance_scores.sort(key=lambda x: x[1], reverse=True)

        # Take top concepts up to limit
        top_concepts = [concept_id for concept_id, _ in importance_scores[:limit]]

        # Prepare concept data
        concept_data = []
        for concept_id in top_concepts:
            try:
                # Get metadata
                metadata = self.concept_metadata.get(concept_id, {})

                # Get embedding
                with torch.no_grad():
                    embedding = self.concept_embeddings.weight[concept_id].cpu().numpy()
                    meaning = self.meaning_vectors[concept_id].cpu().numpy()

                # Create concept data
                concept_info = {
                    "local_id": concept_id,
                    "global_id": self.hive_global_id_map.get(concept_id),
                    "source": metadata.get("source", ""),
                    "type": metadata.get("type", "unknown"),
                    "frequency": self.concept_frequencies[concept_id].item(),
                    "embedding": embedding.tolist(),
                    "meaning": meaning.tolist(),
                    "created_at": metadata.get("created_at", time.time()),
                    "origin": self.hive_origin.get(concept_id),
                    "related_sources": metadata.get("related_sources", []),
                    "modality": metadata.get("modality", "text")
                }

                concept_data.append(concept_info)
            except Exception as e:
                logger.error(f"Error preparing concept {concept_id} for sync: {e}")

        return concept_data

    def mark_concepts_synced(self, concept_ids):
        """Mark concepts as synced with the hive mind"""
        for concept_id in concept_ids:
            if concept_id in self.hive_pending_sync:
                self.hive_pending_sync.remove(concept_id)

    def integrate_hive_concepts(self, hive_concepts, origin_id):
        """Integrate concepts from the hive mind"""
        integrated_count = 0
        updated_count = 0

        for concept_data in hive_concepts:
            global_id = concept_data.get("global_id")
            source = concept_data.get("source", "")
            concept_type = concept_data.get("type", "unknown")
            modality = concept_data.get("modality", "text")

            # Check if we already have this concept by global ID
            existing_local_id = None
            for local_id, mapped_global_id in self.hive_global_id_map.items():
                if mapped_global_id == global_id:
                    existing_local_id = local_id
                    break

            # Or check by source if it's a character concept
            if existing_local_id is None and source and concept_type == "character_sequence":
                existing_local_id = self.source_to_concept.get(source)

            # Convert embedding and meaning to tensors
            embedding = torch.tensor(concept_data["embedding"], dtype=torch.float, device=self.device)
            meaning = torch.tensor(concept_data["meaning"], dtype=torch.float, device=self.device)

            if existing_local_id is not None:
                # Update existing concept
                with torch.no_grad():
                    # Blend embeddings (70% existing, 30% new)
                    existing_embedding = self.concept_embeddings.weight[existing_local_id]
                    blended_embedding = 0.7 * existing_embedding + 0.3 * embedding
                    self.concept_embeddings.weight[existing_local_id] = blended_embedding

                    # Blend meanings
                    existing_meaning = self.meaning_vectors[existing_local_id]
                    blended_meaning = 0.7 * existing_meaning + 0.3 * meaning
                    self.meaning_vectors[existing_local_id] = F.normalize(blended_meaning, dim=0)

                # Update frequency if incoming is higher
                incoming_freq = concept_data.get("frequency", 0)
                if incoming_freq > self.concept_frequencies[existing_local_id].item():
                    self.concept_frequencies[existing_local_id] = incoming_freq

                # Update modality if needed
                existing_modality = self.concept_metadata[existing_local_id].get("modality", "text")
                if existing_modality != modality:
                    # If modalities differ, mark as multimodal
                    self.concept_metadata[existing_local_id]["modality"] = "multimodal"
                    # Remove from old modality set
                    if existing_local_id in self.modality_concepts.get(existing_modality, set()):
                        self.modality_concepts[existing_modality].remove(existing_local_id)
                    # Add to multimodal set
                    self.modality_concepts["multimodal"].add(existing_local_id)

                updated_count += 1
            else:
                # Create new concept
                if concept_type == "character_sequence" and source:
                    # Create character concept
                    local_id = self.add_character_concept(
                        source,
                        hive_private=False,
                        origin=origin_id,
                        global_id=global_id,
                        modality=modality
                    )

                    # Update embedding
                    with torch.no_grad():
                        self.concept_embeddings.weight[local_id] = embedding
                        self.meaning_vectors[local_id] = meaning
                else:
                    # Create semantic concept
                    local_id = self.add_semantic_concept(
                        meaning_vector=embedding,
                        related_sources=concept_data.get("related_sources", []),
                        metadata={
                            "type": concept_type,
                            "created_at": concept_data.get("created_at", time.time()),
                            "frequency": concept_data.get("frequency", 1),
                            "modality": modality
                        },
                        hive_private=False,
                        origin=origin_id,
                        global_id=global_id,
                        modality=modality
                    )

                # Set frequency
                frequency = concept_data.get("frequency", 1)
                self.concept_frequencies[local_id] = frequency

                integrated_count += 1

        logger.info(f"Hive integration: {integrated_count} new concepts, {updated_count} updated")
        return integrated_count, updated_count
    
    def save_checkpoint(self, path, incremental=True):
        """Save concept bank state, optionally incrementally"""
        checkpoint = {
            "next_concept_id": self.next_concept_id,
            "metadata": self.concept_metadata,
            "source_mapping": self.source_to_concept,
            "related_concepts": dict(self.related_concepts),
            "creation_history": self.creation_history[-1000:],  # Limit history
            "categories": {k: list(v) for k, v in self.concept_categories.items()},
            "modality_concepts": {k: list(v) for k, v in self.modality_concepts.items()},
            "hive_shared": list(self.hive_shared_concepts),
            "hive_private": list(self.hive_private_concepts),
            "hive_pending": list(self.hive_pending_sync),
            "hive_origin": self.hive_origin,
            "hive_global_id_map": self.hive_global_id_map
        }
        
        # Only save tensor states if not incremental or first save
        if not incremental or not os.path.exists(path):
            # Full save including embeddings
            checkpoint["embeddings"] = self.concept_embeddings.weight.data.cpu()
            checkpoint["meaning_vectors"] = self.meaning_vectors.cpu()
            checkpoint["frequencies"] = self.concept_frequencies.cpu()
            checkpoint["timestamps"] = self.concept_timestamps.cpu()
            checkpoint["utility"] = self.concept_utility.cpu()
        
        # Save to file
        try:
            with open(path, 'wb') as f:
                pickle.dump(checkpoint, f)
        except Exception as e:
            logger.error(f"Error saving concept bank: {e}")
    
    def load_checkpoint(self, path):
        """Load concept bank state from checkpoint"""
        try:
            with open(path, 'rb') as f:
                checkpoint = pickle.load(f)
            
            # Load metadata and mappings
            self.next_concept_id = checkpoint["next_concept_id"]
            self.concept_metadata = checkpoint["metadata"]
            self.source_to_concept = checkpoint["source_mapping"]
            self.related_concepts = defaultdict(list, checkpoint["related_concepts"])
            self.creation_history = checkpoint["creation_history"]
            
            # Load categories
            self.concept_categories = defaultdict(set)
            for category, concept_ids in checkpoint.get("categories", {}).items():
                self.concept_categories[category] = set(concept_ids)
            
            # Load modality concepts
            if "modality_concepts" in checkpoint:
                self.modality_concepts = {k: set(v) for k, v in checkpoint["modality_concepts"].items()}
            
            # Load hive mind tracking
            if "hive_shared" in checkpoint:
                self.hive_shared_concepts = set(checkpoint["hive_shared"])
                self.hive_private_concepts = set(checkpoint["hive_private"])
                self.hive_pending_sync = set(checkpoint["hive_pending"])
                self.hive_origin = checkpoint.get("hive_origin", {})
                self.hive_global_id_map = checkpoint.get("hive_global_id_map", {})
            
            # Load tensor data if available
            if "embeddings" in checkpoint:
                with torch.no_grad():
                    # Check if we need to resize
                    if checkpoint["embeddings"].shape[0] > self.concept_embeddings.weight.shape[0]:
                        # Create new embeddings with larger size
                        self.concept_embeddings = nn.Embedding(
                            checkpoint["embeddings"].shape[0],
                            self.concept_dim
                        ).to(self.device)
                    
                    # Copy embeddings
                    self.concept_embeddings.weight.data[:checkpoint["embeddings"].shape[0]] = checkpoint["embeddings"].to(self.device)
                    
                    # Load other tensors
                    self.register_buffer("meaning_vectors", checkpoint["meaning_vectors"].to(self.device))
                    self.register_buffer("concept_frequencies", checkpoint["frequencies"].to(self.device))
                    self.register_buffer("concept_timestamps", checkpoint["timestamps"].to(self.device))
                    self.register_buffer("concept_utility", checkpoint["utility"].to(self.device))
            
            logger.info(f"Loaded concept bank with {self.next_concept_id} concepts")
            return True
        except Exception as e:
            logger.error(f"Error loading concept bank: {e}")
            return False


class ThoughtState(nn.Module):
    """Advanced semantic thought space for recursive reasoning"""
    
    def __init__(self, concept_dim, thought_dim=2048, max_thought_depth=16, num_heads=16, 
                superposition_states=4):
        super().__init__()
        self.concept_dim = concept_dim
        self.thought_dim = thought_dim
        self.max_thought_depth = max_thought_depth
        self.num_heads = num_heads
        self.superposition_states = superposition_states
        
        # Thought transformation networks
        self.concept_to_thought = nn.Linear(concept_dim, thought_dim)
        
        # Advanced transformer for thought evolution
        self.thought_evolution = nn.TransformerEncoderLayer(
            d_model=thought_dim,
            nhead=num_heads,
            dim_feedforward=thought_dim*4,
            dropout=0.1,
            activation="gelu",
            batch_first=True
        )
        
        # Context-aware attention for selective information retention
        self.context_attention = nn.MultiheadAttention(
            embed_dim=thought_dim,
            num_heads=num_heads//2,
            batch_first=True
        )
        
        # Recursive pathways
        self.thought_compression = nn.Sequential(
            nn.Linear(thought_dim, thought_dim),
            nn.LayerNorm(thought_dim),
            nn.GELU()
        )
        
        self.thought_projection = nn.Sequential(
            nn.Linear(thought_dim, thought_dim),
            nn.LayerNorm(thought_dim),
            nn.GELU(),
            nn.Linear(thought_dim, concept_dim)
        )
        
        # Memory gate - selectively updates thought memory
        self.memory_gate = nn.Sequential(
            nn.Linear(thought_dim * 2, thought_dim),
            nn.Sigmoid()
        )
        
        # Thought abstraction - creates higher-level representations
        self.thought_abstraction = nn.Sequential(
            nn.Linear(thought_dim, thought_dim // 2),
            nn.GELU(),
            nn.Linear(thought_dim // 2, thought_dim)
        )
        
        # Meta-learning components
        self.learning_rate_controller = nn.Sequential(
            nn.Linear(thought_dim, thought_dim // 2),
            nn.GELU(),
            nn.Linear(thought_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Quantum-inspired superposition
        self.register_buffer("amplitudes", torch.ones(superposition_states) / math.sqrt(superposition_states))
        self.entanglement_layer = nn.Linear(thought_dim * superposition_states, thought_dim)
        
        # Thought mixing modulation - controls thought-to-thought influence
        self.thought_modulation = nn.Parameter(torch.ones(max_thought_depth))
        
        # Modality-specific processing
        self.modality_projections = nn.ModuleDict({
            "text": nn.Identity(),
            "image": nn.Linear(thought_dim, thought_dim),
            "audio": nn.Linear(thought_dim, thought_dim),
            "multimodal": nn.Linear(thought_dim, thought_dim)
        })
        
        # Cross-modal attention
        self.cross_modal_attention = nn.MultiheadAttention(
            embed_dim=thought_dim,
            num_heads=8,
            batch_first=True
        )
        
        # Thought state tracking
        self.thought_memory = None
        self.superposition_memories = None
        self.thought_depth = 0
        self.abstract_thought = None
        self.evolution_history = []
        
        # Modality-specific thought states
        self.modality_thoughts = {}
        
        # Hive mind shared thoughts
        self.shared_thought = None
        self.local_thought = None
        self.personal_factor = 0.8  # 80% local, 20% hive by default
        
        # Reset to initialize
        self.reset()
    
    def reset(self, batch_size=1):
        """Reset thought state"""
        device = next(self.parameters()).device
        self.thought_memory = [torch.zeros(batch_size, 1, self.thought_dim, device=device)]
        self.thought_depth = 0
        self.abstract_thought = torch.zeros(batch_size, 1, self.thought_dim, device=device)
        
        # Initialize superposition states
        self.superposition_memories = [[] for _ in range(self.superposition_states)]
        for i in range(self.superposition_states):
            self.superposition_memories[i].append(torch.zeros(batch_size, 1, self.thought_dim, device=device))
        
        # Reset modality-specific thoughts
        self.modality_thoughts = {
            "text": torch.zeros(batch_size, 1, self.thought_dim, device=device),
            "image": torch.zeros(batch_size, 1, self.thought_dim, device=device),
            "audio": torch.zeros(batch_size, 1, self.thought_dim, device=device),
            "multimodal": torch.zeros(batch_size, 1, self.thought_dim, device=device)
        }
    
    def update(self, concept_embeddings, use_hive_mind=True, modality="text"):
        """Update thought state with new concept embeddings"""
        # Get batch size and sequence length
        batch_size, seq_len, _ = concept_embeddings.shape
        
        # Transform concepts to thought space
        concept_thoughts = self.concept_to_thought(concept_embeddings)
        
        # Apply modality-specific projection
        if modality in self.modality_projections:
            concept_thoughts = self.modality_projections[modality](concept_thoughts)
        
        # Get current thought state
        if batch_size != self.thought_memory[0].shape[0]:
            # Handle batch size mismatch (e.g., during generation)
            self.reset(batch_size)
        
        # Combine all prior thoughts into a weighted context
        prior_thoughts = torch.cat(self.thought_memory, dim=1)
        
        # Use modulation weights to give different importance to different memories
        depth = len(self.thought_memory)
        modulation = F.softmax(self.thought_modulation[:depth], dim=0).view(1, -1, 1)
        weighted_thoughts = prior_thoughts * modulation
        
        # Create abstract thought representation by mixing with existing
        context_vector, _ = self.context_attention(
            self.abstract_thought,
            weighted_thoughts,
            weighted_thoughts
        )
        
        self.abstract_thought = self.thought_abstraction(context_vector)
        
        # Combine with existing thoughts (maintain batch dimension)
        combined_thoughts = torch.cat([
            weighted_thoughts,
            concept_thoughts
        ], dim=1)
        
        # Evolve thought state
        evolved_thought = self.thought_evolution(combined_thoughts)
        
        # Extract latest thought
        latest_thought = evolved_thought[:, -1:, :]
        
        # Compress and enhance with abstract thought
        compressed = self.thought_compression(latest_thought)
        
        # Calculate memory gate (how much to update memory)
        if self.thought_memory:
            gate_input = torch.cat([compressed, self.thought_memory[-1]], dim=-1)
            gate = self.memory_gate(gate_input)
            
            # Apply gating - retain some of old memory when appropriate
            gated_thought = gate * compressed + (1 - gate) * self.thought_memory[-1]
        else:
            gated_thought = compressed
        
        # Update modality-specific thought
        self.modality_thoughts[modality] = gated_thought
        
        # Update superposition states
        for i in range(self.superposition_states):
            # Apply different transformation for each state
            state_transform = torch.roll(compressed, shifts=i+1, dims=-1)

            if len(self.superposition_memories[i]) >= self.max_thought_depth:
                self.superposition_memories[i] = self.superposition_memories[i][1:]

            self.superposition_memories[i].append(state_transform)

        # Check for state collapse
        max_amplitude = torch.max(self.amplitudes).item()
        if max_amplitude > 0.8:
            self._collapse_states()
        
        # Apply meta-learning to adjust adaptation rate
        with torch.no_grad():
            adaptation_rate = self.learning_rate_controller(compressed).item()
            adaptation_rate = 0.1 + 0.4 * adaptation_rate  # Range from 0.1 to 0.5
        
        # Store local thought
        self.local_thought = compressed
        
        # Integrate with hive mind if enabled
        if use_hive_mind and self.shared_thought is not None:
            # Blend local and shared thoughts
            blended = self.personal_factor * compressed + (1 - self.personal_factor) * self.shared_thought
            compressed = blended
        
        # If we have thoughts from multiple modalities, integrate them
        if any(torch.norm(t).item() > 0.1 for m, t in self.modality_thoughts.items() if m != modality):
            # Cross-modal integration
            modal_thoughts = [t for m, t in self.modality_thoughts.items() 
                              if m != modality and torch.norm(t).item() > 0.1]
            
            if modal_thoughts:
                # Stack modal thoughts for cross-attention
                other_modalities = torch.cat(modal_thoughts, dim=1)
                
                # Apply cross-modal attention
                attended, _ = self.cross_modal_attention(
                    compressed, other_modalities, other_modalities
                )
                
                # Blend with current compression
                compressed = 0.7 * compressed + 0.3 * attended
        
        # Store in memory (limiting depth)
        self.thought_memory.append(compressed)
        if len(self.thought_memory) > self.max_thought_depth:
            self.thought_memory = self.thought_memory[1:]
        
        self.thought_depth = min(self.thought_depth + 1, self.max_thought_depth)
        
        # Track evolution
        self.evolution_history.append({
            "timestamp": time.time(),
            "adaptation_rate": adaptation_rate,
            "modality": modality
        })
        
        return compressed
    
    def _collapse_states(self):
        """Collapse superposition states"""
        # Find dominant state
        dominant_idx = torch.argmax(self.amplitudes).item()

        # Replace main thought memory with dominant superposition
        if self.superposition_memories[dominant_idx]:
            self.thought_memory = self.superposition_memories[dominant_idx].copy()

        # Reset amplitudes to equal superposition
        with torch.no_grad():
            self.amplitudes.fill_(1.0 / math.sqrt(self.superposition_states))
    
    def get_thought_context(self, length=None, use_superposition=True):
        """Get full thought context for recursive reasoning"""
        if not use_superposition or not self.superposition_memories[0]:
            # Return all thought vectors or limited by length
            if length is None or length >= len(self.thought_memory):
                return torch.cat(self.thought_memory, dim=1)
            else:
                return torch.cat(self.thought_memory[-length:], dim=1)
        else:
            # Get entangled context from superpositions
            contexts = []
            for i in range(self.superposition_states):
                if not self.superposition_memories[i]:
                    contexts.append(torch.cat(self.thought_memory, dim=1))
                else:
                    contexts.append(torch.cat(self.superposition_memories[i], dim=1))

            # Apply amplitudes
            weighted_contexts = []
            for i, context in enumerate(contexts):
                weighted_contexts.append(context * self.amplitudes[i])

            # Combine contexts
            combined = torch.cat(weighted_contexts, dim=-1)

            # Apply entanglement
            return self.entanglement_layer(combined)
    
    def get_abstract_thought(self):
        """Get the abstract thought representation"""
        return self.abstract_thought
    
    def get_modality_thought(self, modality="text"):
        """Get thought state for a specific modality"""
        return self.modality_thoughts.get(modality, self.thought_memory[-1])
    
    def project_to_concept_space(self, thought=None, include_abstract=True, modality="text"):
        """Project thought back to concept space for recursive reasoning"""
        if thought is None:
            thought = self.thought_memory[-1]
        
        # Optionally include abstract thought
        if include_abstract and self.abstract_thought is not None:
            combined = (thought + self.abstract_thought) / 2
            
            # Apply modality-specific projection if needed
            if modality != "text" and modality in self.modality_projections:
                combined = self.modality_projections[modality](combined)
                
            return self.thought_projection(combined)
        
        # Apply modality-specific projection if needed
        if modality != "text" and modality in self.modality_projections:
            thought = self.modality_projections[modality](thought)
        
        # Project thought to concept space
        return self.thought_projection(thought)
    
    def set_shared_thought(self, shared_thought_tensor, blend_factor=0.3):
        """Set shared thought from hive mind"""
        if shared_thought_tensor is not None:
            # Store shared thought
            self.shared_thought = shared_thought_tensor

            # Adjust personal factor if specified
            if blend_factor is not None:
                self.personal_factor = 1.0 - blend_factor

    def get_shared_thought(self):
        """Get local thought for sharing with hive mind"""
        if self.local_thought is not None:
            return self.local_thought.detach().cpu().numpy()
        return None
    
    def get_quantum_amplitudes(self):
        """Get current amplitudes of quantum states"""
        return self.amplitudes.detach().cpu().numpy()
    
    def grow(self, new_concept_dim):
        """Grow thought state to handle larger concept dimensions"""
        if new_concept_dim <= self.concept_dim:
            return False
        
        # Create new input projection
        new_concept_to_thought = nn.Linear(
            new_concept_dim, 
            self.thought_dim
        ).to(self.concept_to_thought.weight.device)
        
        # Transfer weights
        with torch.no_grad():
            # Copy existing weights
            new_concept_to_thought.weight[:, :self.concept_dim].copy_(
                self.concept_to_thought.weight
            )
            
            if self.concept_to_thought.bias is not None:
                new_concept_to_thought.bias.copy_(self.concept_to_thought.bias)
        
        # Replace projection
        self.concept_to_thought = new_concept_to_thought
        
        # Create new output projection
        new_thought_projection = nn.Sequential(
            nn.Linear(self.thought_dim, self.thought_dim),
            nn.LayerNorm(self.thought_dim),
            nn.GELU(),
            nn.Linear(self.thought_dim, new_concept_dim)
        ).to(self.thought_projection[0].weight.device)
        
        # Transfer weights for final layer
        with torch.no_grad():
            # Copy existing weights for first parts
            new_thought_projection[0].weight.copy_(self.thought_projection[0].weight)
            new_thought_projection[0].bias.copy_(self.thought_projection[0].bias)
            new_thought_projection[1].weight.copy_(self.thought_projection[1].weight)
            new_thought_projection[1].bias.copy_(self.thought_projection[1].bias)
            
            # Partially copy final layer
            old_final = self.thought_projection[-1]
            new_final = new_thought_projection[-1]
            new_final.weight[:self.concept_dim, :].copy_(old_final.weight)
            new_final.bias[:self.concept_dim].copy_(old_final.bias)
        
        # Replace projection
        self.thought_projection = new_thought_projection
        
        # Grow modality projections
        new_modality_projections = nn.ModuleDict()
        for modality, projection in self.modality_projections.items():
            if modality == "text":
                new_modality_projections[modality] = nn.Identity()
            else:
                new_projection = nn.Linear(self.thought_dim, self.thought_dim).to(
                    projection.weight.device if hasattr(projection, 'weight') else self.concept_to_thought.weight.device
                )
                if hasattr(projection, 'weight'):
                    new_projection.weight.copy_(projection.weight)
                    new_projection.bias.copy_(projection.bias)
                new_modality_projections[modality] = new_projection
        
        self.modality_projections = new_modality_projections
        
        # Update dimension
        self.concept_dim = new_concept_dim
        
        return True


class TemporalMemory:
    """Long-term temporal memory for retaining important information across sessions"""
    
    def __init__(self, capacity=10000, vector_dim=1536, device="cuda"):
        self.capacity = capacity
        self.vector_dim = vector_dim
        self.device = device
        
        # Memory storage
        self.keys = torch.zeros(capacity, vector_dim, device=device)  # Concept vectors
        self.values = torch.zeros(capacity, vector_dim, device=device)  # Associated information
        self.timestamps = torch.zeros(capacity, dtype=torch.float, device=device)
        self.importance = torch.zeros(capacity, dtype=torch.float, device=device)
        self.metadata = [None] * capacity  # Structured metadata about memories
        
        # Memory usage tracking
        self.next_index = 0
        self.is_full = False
        
        # Interaction tracking
        self.access_counts = torch.zeros(capacity, dtype=torch.int, device=device)
        self.last_access = torch.zeros(capacity, dtype=torch.float, device=device)
        
        # Categories for efficient retrieval
        self.category_indices = defaultdict(list)
    
    def store(self, key_vector, value_vector, metadata=None, importance=1.0, category="general"):
        """Store a new memory"""
        # Find storage position
        if self.is_full:
            # Replace least important memory
            if random.random() < 0.9:  # 90% of the time use importance-based replacement
                _, index = torch.min(self.importance, dim=0)
                index = index.item()
            else:  # 10% random replacement for exploration
                index = random.randint(0, self.capacity - 1)
        else:
            index = self.next_index
            self.next_index += 1
            if self.next_index >= self.capacity:
                self.is_full = True
                self.next_index = self.capacity
        
        # Store memory
        self.keys[index] = F.normalize(key_vector, dim=0)
        self.values[index] = value_vector
        self.timestamps[index] = time.time()
        self.importance[index] = importance
        self.metadata[index] = metadata or {}
        
        # Reset access stats
        self.access_counts[index] = 0
        self.last_access[index] = 0
        
        # Add to category
        self.category_indices[category].append(index)
        if "category" not in self.metadata[index]:
            self.metadata[index]["category"] = category
        
        return index
    
    def retrieve(self, query_vector, top_k=5, category=None, recency_weight=0.2):
        """Retrieve memories similar to query vector"""
        # Normalize query
        query_vector = F.normalize(query_vector, dim=0)
        
        # Filter by category if specified
        if category:
            indices = self.category_indices.get(category, [])
            if not indices:
                return []
            
            # Extract keys for these indices
            keys = self.keys[indices]
            
            # Calculate similarities
            similarities = F.cosine_similarity(query_vector.unsqueeze(0), keys, dim=1)
            
            # Factor in recency if requested
            if recency_weight > 0:
                # Get timestamps for indices and normalize
                times = self.timestamps[indices]
                max_time = torch.max(times)
                min_time = torch.min(times)
                if max_time > min_time:
                    normalized_times = (times - min_time) / (max_time - min_time)
                    # Combine similarity with recency
                    combined_score = (1 - recency_weight) * similarities + recency_weight * normalized_times
                else:
                    combined_score = similarities
            else:
                combined_score = similarities
            
            # Get top-k results
            if len(combined_score) <= top_k:
                sorted_indices = torch.argsort(combined_score, descending=True)
                result_indices = [indices[i] for i in sorted_indices]
            else:
                values, sorted_indices = torch.topk(combined_score, top_k)
                result_indices = [indices[i.item()] for i in sorted_indices]
        else:
            # Need to handle empty memory
            if self.next_index == 0 and not self.is_full:
                return []
            
            # Use all valid memories
            valid_keys = self.keys[:self.next_index] if not self.is_full else self.keys
            
            # Calculate similarities
            similarities = F.cosine_similarity(query_vector.unsqueeze(0), valid_keys, dim=1)
            
            # Factor in recency if requested
            if recency_weight > 0:
                valid_times = self.timestamps[:self.next_index] if not self.is_full else self.timestamps
                max_time = torch.max(valid_times)
                min_time = torch.min(valid_times)
                if max_time > min_time:
                    normalized_times = (valid_times - min_time) / (max_time - min_time)
                    combined_score = (1 - recency_weight) * similarities + recency_weight * normalized_times
                else:
                    combined_score = similarities
            else:
                combined_score = similarities
            
            # Get top-k results
            values, indices = torch.topk(combined_score, min(top_k, len(combined_score)))
            result_indices = indices.tolist()
        
        # Update access statistics
        for idx in result_indices:
            self.access_counts[idx] += 1
            self.last_access[idx] = time.time()
        
        # Return results
        results = []
        for idx in result_indices:
            results.append({
                "key": self.keys[idx],
                "value": self.values[idx],
                "metadata": self.metadata[idx],
                "timestamp": self.timestamps[idx].item(),
                "importance": self.importance[idx].item(),
                "index": idx
            })
        
        return results
    
    def update_importance(self, index, importance_delta):
        """Update importance of a specific memory"""
        if 0 <= index < self.capacity:
            self.importance[index] = max(0.0, min(10.0, self.importance[index] + importance_delta))
            return True
        return False
    
    def forget(self, indices):
        """Explicitly forget (remove) specific memories"""
        for index in indices:
            if 0 <= index < self.capacity:
                # Reset memory
                self.keys[index].zero_()
                self.values[index].zero_()
                self.timestamps[index] = 0
                self.importance[index] = 0
                self.access_counts[index] = 0
                self.last_access[index] = 0
                
                # Remove from categories
                category = self.metadata[index].get("category", "general")
                if index in self.category_indices.get(category, []):
                    self.category_indices[category].remove(index)
                
                self.metadata[index] = None
    
    def consolidate(self):
        """Consolidate memories by merging similar ones and pruning least important"""
        # Skip if memory is mostly empty
        if self.next_index < 10 and not self.is_full:
            return 0
        
        # Find candidate pairs for consolidation
        consolidated = 0
        threshold = 0.85  # Similarity threshold for consolidation
        
        # Get valid indices
        valid_indices = list(range(self.next_index)) if not self.is_full else list(range(self.capacity))
        valid_indices = [i for i in valid_indices if self.metadata[i] is not None]
        
        # Find clusters of similar memories
        clusters = []
        remaining = set(valid_indices)
        
        while remaining:
            # Take a random seed memory
            seed = random.choice(list(remaining))
            remaining.remove(seed)
            
            # Find similar memories to seed
            seed_key = self.keys[seed]
            similarities = F.cosine_similarity(seed_key.unsqueeze(0), self.keys[list(remaining)], dim=1)
            
            # Form a cluster
            cluster = [seed]
            for i, rem_idx in enumerate(list(remaining)):
                if similarities[i] > threshold:
                    cluster.append(rem_idx)
                    remaining.remove(rem_idx)
            
            if len(cluster) > 1:  # Only add multi-memory clusters
                clusters.append(cluster)
        
        # Consolidate each cluster
        for cluster in clusters:
            if len(cluster) < 2:
                continue
                
            # Find most important memory in cluster to keep
            importances = [self.importance[i].item() for i in cluster]
            keep_idx = cluster[importances.index(max(importances))]
            
            # Get mean key and value
            keys = self.keys[cluster]
            values = self.values[cluster]
            mean_key = torch.mean(keys, dim=0)
            mean_value = torch.mean(values, dim=0)
            
            # Normalize
            mean_key = F.normalize(mean_key, dim=0)
            
            # Update the kept memory with combined information
            self.keys[keep_idx] = mean_key
            self.values[keep_idx] = mean_value
            self.importance[keep_idx] = max(importances) * 1.1  # Boost importance
            
            # Merge metadata
            combined_metadata = {"consolidated_from": cluster}
            for i in cluster:
                if self.metadata[i]:
                    for k, v in self.metadata[i].items():
                        if k not in combined_metadata:
                            combined_metadata[k] = v
            
            self.metadata[keep_idx].update(combined_metadata)
            
            # Forget the redundant memories
            forget_indices = [i for i in cluster if i != keep_idx]
            self.forget(forget_indices)
            
            consolidated += len(forget_indices)
        
        return consolidated
    
    def stats(self):
        """Get memory statistics"""
        # Count valid memories
        valid_count = sum(1 for m in self.metadata if m is not None)
        
        # Calculate average importance
        avg_importance = torch.mean(self.importance[:self.next_index]).item() if self.next_index > 0 else 0
        
        # Get category counts
        category_counts = {cat: len(indices) for cat, indices in self.category_indices.items()}
        
        # Get temporal stats
        if self.next_index > 0:
            oldest = torch.min(self.timestamps[:self.next_index]).item()
            newest = torch.max(self.timestamps[:self.next_index]).item()
            time_span = newest - oldest if newest > oldest else 0
        else:
            oldest = 0
            newest = 0
            time_span = 0
        
        return {
            "capacity": self.capacity,
            "used": valid_count,
            "avg_importance": avg_importance,
            "categories": category_counts,
            "time_span_seconds": time_span
        }
    
    def save(self, path):
        """Save memory to disk"""
        # Prepare serializable data
        data = {
            "keys": self.keys.cpu().numpy(),
            "values": self.values.cpu().numpy(),
            "timestamps": self.timestamps.cpu().numpy(),
            "importance": self.importance.cpu().numpy(),
            "access_counts": self.access_counts.cpu().numpy(),
            "last_access": self.last_access.cpu().numpy(),
            "metadata": self.metadata,
            "next_index": self.next_index,
            "is_full": self.is_full,
            "category_indices": dict(self.category_indices)
        }
        
        try:
            with open(path, "wb") as f:
                pickle.dump(data, f)
            return True
        except Exception as e:
            logger.error(f"Error saving temporal memory: {e}")
            return False
    
    def load(self, path):
        """Load memory from disk"""
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            
            # Load data to tensors
            self.keys = torch.tensor(data["keys"], device=self.device)
            self.values = torch.tensor(data["values"], device=self.device)
            self.timestamps = torch.tensor(data["timestamps"], device=self.device)
            self.importance = torch.tensor(data["importance"], device=self.device)
            self.access_counts = torch.tensor(data["access_counts"], device=self.device)
            self.last_access = torch.tensor(data["last_access"], device=self.device)
            
            # Load metadata
            self.metadata = data["metadata"]
            self.next_index = data["next_index"]
            self.is_full = data["is_full"]
            
            # Load category indices
            self.category_indices = defaultdict(list)
            for category, indices in data["category_indices"].items():
                self.category_indices[category] = indices
            
            return True
        except Exception as e:
            logger.error(f"Error loading temporal memory: {e}")
            return False


class PatternMemory:
    """Advanced pattern recognition and storage system"""
    
    def __init__(self, capacity=50000, min_frequency=5):
        self.capacity = capacity
        self.min_frequency = min_frequency
        self.patterns = {}  # pattern -> frequency
        self.context_patterns = defaultdict(lambda: defaultdict(int))  # context -> pattern -> frequency
        self.timestamps = {}  # pattern -> last seen timestamp
        self.pattern_utilities = {}  # pattern -> utility score
        self.pattern_categories = defaultdict(set)  # category -> set of patterns
        
        # Sequential pattern tracking
        self.sequential_patterns = defaultdict(int)  # (pattern1, pattern2) -> frequency
        
        # Hive mind tracking
        self.shared_patterns = set()
        self.private_patterns = set()
        self.pending_sync_patterns = set()
        
        # Track patterns by modality
        self.modality_patterns = {
            "text": set(),
            "image": set(),
            "audio": set(),
            "multimodal": set()
        }
        
        # Thread safety
        self.pattern_lock = threading.RLock()
    
    def add_pattern(self, pattern, context=None, category="general", private=False, modality="text"):
        """Add a pattern to memory"""
        with self.pattern_lock:
            # Convert pattern to string if it's not
            if not isinstance(pattern, str):
                pattern = str(pattern)
            
            # Update pattern frequency
            if pattern in self.patterns:
                self.patterns[pattern] += 1
            else:
                # If at capacity, remove least useful pattern
                if len(self.patterns) >= self.capacity:
                    # Find least useful pattern
                    least_useful = min(
                        self.pattern_utilities.items(), 
                        key=lambda x: x[1]
                    )[0] if self.pattern_utilities else min(
                        self.timestamps.items(),
                        key=lambda x: x[1]
                    )[0]
                    
                    # Remove it from all tracking
                    del self.patterns[least_useful]
                    del self.timestamps[least_useful]
                    if least_useful in self.pattern_utilities:
                        del self.pattern_utilities[least_useful]
                    
                    # Remove from hive mind tracking
                    self.shared_patterns.discard(least_useful)
                    self.private_patterns.discard(least_useful)
                    self.pending_sync_patterns.discard(least_useful)
                    
                    # Remove from modality tracking
                    for m_patterns in self.modality_patterns.values():
                        m_patterns.discard(least_useful)
                    
                    # Remove from categories
                    for cat_patterns in self.pattern_categories.values():
                        if least_useful in cat_patterns:
                            cat_patterns.remove(least_useful)
                
                self.patterns[pattern] = 1
                self.pattern_categories[category].add(pattern)
                
                # Track modality
                self.modality_patterns[modality].add(pattern)
            
            # Update timestamp
            self.timestamps[pattern] = time.time()
            
            # Update utility score - frequency weighted by recency
            recency = 1.0  # Most recent gets full weight
            if pattern in self.pattern_utilities:
                # Reduce weight of old utility
                self.pattern_utilities[pattern] = 0.9 * self.pattern_utilities[pattern] + 0.1 * self.patterns[pattern] * recency
            else:
                self.pattern_utilities[pattern] = self.patterns[pattern] * recency
            
            # Update context-specific pattern if provided
            if context:
                if not isinstance(context, str):
                    context = str(context)
                self.context_patterns[context][pattern] += 1
            
            # Update hive mind tracking
            if private:
                self.private_patterns.add(pattern)
                self.shared_patterns.discard(pattern)
            else:
                self.shared_patterns.add(pattern)
                self.private_patterns.discard(pattern)
                self.pending_sync_patterns.add(pattern)
    
    def add_sequential_pattern(self, pattern1, pattern2):
        """Track sequential patterns (pattern1 followed by pattern2)"""
        with self.pattern_lock:
            if not isinstance(pattern1, str):
                pattern1 = str(pattern1)
            if not isinstance(pattern2, str):
                pattern2 = str(pattern2)
                
            key = (pattern1, pattern2)
            self.sequential_patterns[key] += 1
    
    def get_frequent_patterns(self, limit=100, include_private=True, category=None, modality=None):
        """Get most frequent patterns, optionally filtered by category and modality"""
        with self.pattern_lock:
            filtered_patterns = []
            
            for p, f in self.patterns.items():
                if f < self.min_frequency:
                    continue
                
                # Filter by privacy
                if not include_private and p in self.private_patterns:
                    continue
                
                # Filter by category
                if category and p not in self.pattern_categories.get(category, set()):
                    continue
                    
                # Filter by modality
                if modality and p not in self.modality_patterns.get(modality, set()):
                    continue
                
                filtered_patterns.append((p, f))
            
            # Sort by frequency and return top patterns
            return sorted(filtered_patterns, key=lambda x: x[1], reverse=True)[:limit]
    
    def get_likely_next_patterns(self, current_pattern, limit=10):
        """Get patterns likely to follow the current pattern"""
        with self.pattern_lock:
            if not isinstance(current_pattern, str):
                current_pattern = str(current_pattern)
                
            # Find sequential patterns starting with current_pattern
            next_patterns = []
            for (p1, p2), freq in self.sequential_patterns.items():
                if p1 == current_pattern and freq >= self.min_frequency:
                    next_patterns.append((p2, freq))
            
            # Sort by frequency
            next_patterns.sort(key=lambda x: x[1], reverse=True)
            return next_patterns[:limit]
    
    def get_context_patterns(self, context, limit=20, modality=None):
        """Get patterns associated with a specific context"""
        with self.pattern_lock:
            if not isinstance(context, str):
                context = str(context)
                
            if context not in self.context_patterns:
                return []
            
            patterns = []
            for p, f in self.context_patterns[context].items():
                # Filter by modality if requested
                if modality and p not in self.modality_patterns.get(modality, set()):
                    continue
                patterns.append((p, f))
            
            return sorted(patterns, key=lambda x: x[1], reverse=True)[:limit]
    
    def get_pattern_frequency(self, pattern):
        """Get frequency of a specific pattern"""
        with self.pattern_lock:
            if not isinstance(pattern, str):
                pattern = str(pattern)
            return self.patterns.get(pattern, 0)
    
    def get_pattern_utility(self, pattern):
        """Get utility score of a specific pattern"""
        with self.pattern_lock:
            if not isinstance(pattern, str):
                pattern = str(pattern)
            return self.pattern_utilities.get(pattern, 0)
    
    def merge_patterns(self, pattern1, pattern2, private=False, modality=None):
        """Merge two patterns into a single compound pattern"""
        with self.pattern_lock:
            if not isinstance(pattern1, str):
                pattern1 = str(pattern1)
            if not isinstance(pattern2, str):
                pattern2 = str(pattern2)
                
            compound = pattern1 + pattern2  # This could be more sophisticated
            
            # Sum frequencies of component patterns
            frequency = min(self.patterns.get(pattern1, 0), self.patterns.get(pattern2, 0))
            
            # Only add if significant
            if frequency >= self.min_frequency // 2:
                self.patterns[compound] = frequency
                self.timestamps[compound] = time.time()
                
                # Utility starts as average of components
                self.pattern_utilities[compound] = (
                    self.pattern_utilities.get(pattern1, 0) + 
                    self.pattern_utilities.get(pattern2, 0)
                ) / 2
                
                # Add to categories from both parents
                for category, patterns in self.pattern_categories.items():
                    if pattern1 in patterns or pattern2 in patterns:
                        self.pattern_categories[category].add(compound)
                
                # Update hive mind tracking
                if private or pattern1 in self.private_patterns or pattern2 in self.private_patterns:
                    self.private_patterns.add(compound)
                else:
                    self.shared_patterns.add(compound)
                    self.pending_sync_patterns.add(compound)
                
                # Determine modality of merged pattern
                pattern1_modality = next((m for m, patterns in self.modality_patterns.items() 
                                        if pattern1 in patterns), "text")
                pattern2_modality = next((m for m, patterns in self.modality_patterns.items() 
                                        if pattern2 in patterns), "text")
                                        
                # If modalities differ, it's multimodal
                if modality:
                    merged_modality = modality
                elif pattern1_modality != pattern2_modality:
                    merged_modality = "multimodal"
                else:
                    merged_modality = pattern1_modality
                    
                # Track modality
                self.modality_patterns[merged_modality].add(compound)
                
                return compound
            
            return None
    
    def find_pattern_clusters(self, min_overlap=0.5, min_cluster_size=3):
        """Find clusters of similar patterns"""
        with self.pattern_lock:
            # Only consider frequent patterns
            frequent_patterns = [p for p, f in self.patterns.items() if f >= self.min_frequency]
            if len(frequent_patterns) < min_cluster_size:
                return []
            
            # Calculate similarity between patterns
            similarities = {}
            for i, p1 in enumerate(frequent_patterns):
                for j, p2 in enumerate(frequent_patterns[i+1:], i+1):
                    # Simple similarity: character overlap ratio
                    if len(p1) == 0 or len(p2) == 0:
                        similarity = 0
                    else:
                        shorter, longer = (p1, p2) if len(p1) <= len(p2) else (p2, p1)
                        overlap = sum(1 for c in shorter if c in longer)
                        similarity = overlap / len(shorter)
                    
                    if similarity >= min_overlap:
                        similarities[(i, j)] = similarity
            
            # Group patterns into clusters using simple algorithm
            clusters = []
            used_patterns = set()
            
            for (i, j), sim in sorted(similarities.items(), key=lambda x: x[1], reverse=True):
                if i in used_patterns or j in used_patterns:
                    continue
                    
                # Start a new cluster
                cluster = {i, j}
                used_patterns.update(cluster)
                
                # Find other similar patterns
                for k in range(len(frequent_patterns)):
                    if k in used_patterns:
                        continue
                        
                    # Check similarity to all patterns in the cluster
                    similar_to_all = True
                    for c in cluster:
                        pair = (min(c, k), max(c, k))
                        if pair not in similarities:
                            similar_to_all = False
                            break
                    
                    if similar_to_all:
                        cluster.add(k)
                        used_patterns.add(k)
                
                if len(cluster) >= min_cluster_size:
                    clusters.append([frequent_patterns[i] for i in cluster])
            
            return clusters
    
    def prune_patterns(self, utility_threshold=0.1, max_prune=1000):
        """Prune rarely used patterns to maintain memory efficiency"""
        with self.pattern_lock:
            # Get patterns with low utility
            low_utility = [(p, u) for p, u in self.pattern_utilities.items() 
                           if u < utility_threshold]
            
            # Sort by utility (ascending)
            low_utility.sort(key=lambda x: x[1])
            
            # Prune up to max_prune patterns
            for pattern, _ in low_utility[:max_prune]:
                if pattern in self.patterns:
                    del self.patterns[pattern]
                if pattern in self.timestamps:
                    del self.timestamps[pattern]
                if pattern in self.pattern_utilities:
                    del self.pattern_utilities[pattern]
                
                # Remove from hive mind tracking
                self.shared_patterns.discard(pattern)
                self.private_patterns.discard(pattern)
                self.pending_sync_patterns.discard(pattern)
                
                # Remove from modality tracking
                for m_patterns in self.modality_patterns.values():
                    if pattern in m_patterns:
                        m_patterns.remove(pattern)
                
                # Remove from categories
                for cat_patterns in self.pattern_categories.values():
                    if pattern in cat_patterns:
                        cat_patterns.remove(pattern)
            
            return len(low_utility[:max_prune])
    
    def observe_sequence(self, text, min_length=2, max_length=16):
        """
        Observe a text sequence and extract/learn patterns from it.
        This is the main method for learning patterns from input text.
        """
        if not text or len(text) < min_length:
            return []
        
        discovered_patterns = []
        
        with self.pattern_lock:
            # Extract n-grams of various lengths
            for n in range(min_length, min(max_length + 1, len(text) + 1)):
                for i in range(len(text) - n + 1):
                    pattern = text[i:i+n]
                    
                    # Skip patterns that are all whitespace
                    if pattern.strip():
                        # Update or add pattern
                        if pattern in self.patterns:
                            self.patterns[pattern] += 1
                        else:
                            self.patterns[pattern] = 1
                        
                        self.timestamps[pattern] = time.time()
                        
                        # Track as text modality
                        self.modality_patterns["text"].add(pattern)
                        
                        # Add to shared patterns for hive sync
                        if pattern not in self.private_patterns:
                            self.shared_patterns.add(pattern)
                            if self.patterns[pattern] >= self.min_frequency:
                                self.pending_sync_patterns.add(pattern)
                        
                        discovered_patterns.append(pattern)
            
            # Track sequential patterns (bigrams of words)
            words = text.split()
            for i in range(len(words) - 1):
                self.add_sequential_pattern(words[i], words[i+1])
        
        return discovered_patterns
    
    def extract_patterns(self, text, min_frequency=None):
        """
        Extract known frequent patterns from text.
        Returns patterns that meet the frequency threshold.
        """
        if min_frequency is None:
            min_frequency = self.min_frequency
        
        found_patterns = []
        
        with self.pattern_lock:
            # Check for known patterns in the text
            for pattern, freq in self.patterns.items():
                if freq >= min_frequency and pattern in text:
                    found_patterns.append({
                        "pattern": pattern,
                        "frequency": freq,
                        "utility": self.pattern_utilities.get(pattern, 0)
                    })
        
        # Sort by frequency
        found_patterns.sort(key=lambda x: x["frequency"], reverse=True)
        
        return found_patterns
    
    def get_stats(self):
        """Get memory statistics"""
        with self.pattern_lock:
            # Count patterns
            total_patterns = len(self.patterns)
            frequent_patterns = sum(1 for f in self.patterns.values() if f >= self.min_frequency)
            
            # Top patterns
            top_patterns = self.get_frequent_patterns(limit=10)
            
            # Category counts
            category_counts = {category: len(patterns) for category, patterns in self.pattern_categories.items()}
            
            # Sequential pattern stats
            sequential_count = len(self.sequential_patterns)
            
            # Modality counts
            modality_counts = {modality: len(patterns) for modality, patterns in self.modality_patterns.items()}
            
            # Hive mind stats
            hive_stats = {
                "shared": len(self.shared_patterns),
                "private": len(self.private_patterns),
                "pending_sync": len(self.pending_sync_patterns)
            }
            
            return {
                "total_patterns": total_patterns,
                "frequent_patterns": frequent_patterns,
                "top_patterns": top_patterns,
                "category_counts": category_counts,
                "sequential_patterns": sequential_count,
                "modality_counts": modality_counts,
                "hive_mind": hive_stats
            }
    
    def get_patterns_for_sync(self, limit=500):
        """Get patterns that need to be synced with the hive mind"""
        patterns_to_sync = []

        for pattern in self.pending_sync_patterns:
            if pattern in self.patterns and pattern not in self.private_patterns:
                # Get pattern modality
                modality = next((m for m, patterns in self.modality_patterns.items() 
                               if pattern in patterns), "text")
                               
                patterns_to_sync.append({
                    "pattern": pattern,
                    "frequency": self.patterns[pattern],
                    "utility": self.pattern_utilities.get(pattern, 0),
                    "timestamp": self.timestamps.get(pattern, time.time()),
                    "modality": modality
                })

                if len(patterns_to_sync) >= limit:
                    break

        return patterns_to_sync

    def mark_patterns_synced(self, patterns):
        """Mark patterns as synced with hive mind"""
        for pattern in patterns:
            self.pending_sync_patterns.discard(pattern)
    
    def integrate_patterns_from_hive(self, pattern_data_list, origin_id):
        """Integrate patterns received from hive mind"""
        integrated = 0
        updated = 0
        
        with self.pattern_lock:
            for data in pattern_data_list:
                pattern = data.get("pattern", "")
                if not pattern:
                    continue
                    
                frequency = data.get("frequency", 1)
                utility = data.get("utility", 0.5)
                timestamp = data.get("timestamp", time.time())
                modality = data.get("modality", "text")
                
                if pattern in self.patterns:
                    # Update existing pattern
                    self.patterns[pattern] = max(self.patterns[pattern], frequency)
                    self.pattern_utilities[pattern] = max(
                        self.pattern_utilities.get(pattern, 0), utility
                    )
                    updated += 1
                else:
                    # Add new pattern
                    self.patterns[pattern] = frequency
                    self.timestamps[pattern] = timestamp
                    self.pattern_utilities[pattern] = utility
                    self.shared_patterns.add(pattern)
                    self.modality_patterns[modality].add(pattern)
                    integrated += 1
        
        return integrated, updated
    
    def save_to_json(self, path):
        """Save patterns to JSON file"""
        with self.pattern_lock:
            data = {
                "patterns": dict(self.patterns),
                "timestamps": {k: v for k, v in self.timestamps.items()},
                "utilities": dict(self.pattern_utilities),
                "shared": list(self.shared_patterns),
                "private": list(self.private_patterns),
                "pending": list(self.pending_sync_patterns)
            }
        
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load_from_json(self, path):
        """Load patterns from JSON file"""
        try:
            with open(path, 'r') as f:
                data = json.load(f)
            
            with self.pattern_lock:
                self.patterns = data.get("patterns", {})
                self.timestamps = data.get("timestamps", {})
                self.pattern_utilities = data.get("utilities", {})
                self.shared_patterns = set(data.get("shared", []))
                self.private_patterns = set(data.get("private", []))
                self.pending_sync_patterns = set(data.get("pending", []))
            
            return True
        except Exception as e:
            logger.error(f"Error loading patterns: {e}")
            return False


###########################################
# CHARACTER ENCODER
###########################################

class CharacterEncoder(nn.Module):
    """
    Encodes raw character sequences into concept space.
    This is the bridge between raw text and SAM's concept-based processing.
    No tokenization - pure character-level understanding.
    """
    
    def __init__(self, concept_dim=1536, hidden_dim=512, max_chars=256, num_layers=4,
                 num_heads=8, dropout=0.1, device="cuda"):
        super().__init__()
        self.concept_dim = concept_dim
        self.hidden_dim = hidden_dim
        self.max_chars = max_chars
        self.device = device
        
        # Character embedding - all possible byte values
        self.char_embedding = nn.Embedding(max_chars, hidden_dim)
        
        # Positional encoding for character positions
        self.register_buffer("position_encoding", self._create_position_encoding(16384, hidden_dim))
        
        # Local context convolutions - capture character-level patterns
        self.local_conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.local_conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2)
        self.local_conv3 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=7, padding=3)
        
        # Gated combination of convolution outputs
        self.conv_gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.Sigmoid()
        )
        self.conv_transform = nn.Linear(hidden_dim * 3, hidden_dim)
        
        # Transformer layers for global context
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Projection to concept space
        self.concept_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, concept_dim),
            nn.LayerNorm(concept_dim)
        )
        
        # Segmentation head - learns to identify concept boundaries
        self.segment_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Concept formation head - creates new concept representations
        self.concept_formation = nn.Sequential(
            nn.Linear(hidden_dim, concept_dim),
            nn.LayerNorm(concept_dim),
            nn.GELU()
        )
        
    def _create_position_encoding(self, max_len, d_model):
        """Create sinusoidal position encoding"""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # [1, max_len, d_model]
    
    def forward(self, char_ids, attention_mask=None):
        """
        Encode character sequences into concept space.
        
        Args:
            char_ids: [batch_size, seq_len] - Character IDs (0-255)
            attention_mask: [batch_size, seq_len] - 1 for valid, 0 for padding
            
        Returns:
            concept_embeddings: [batch_size, seq_len, concept_dim]
            segment_scores: [batch_size, seq_len] - Concept boundary probabilities
        """
        batch_size, seq_len = char_ids.shape
        
        # Clamp character IDs to valid range
        char_ids = torch.clamp(char_ids, 0, self.max_chars - 1)
        
        # Character embedding + positional encoding
        x = self.char_embedding(char_ids)  # [B, L, H]
        x = x + self.position_encoding[:, :seq_len, :]
        
        # Apply local convolutions
        x_conv = x.transpose(1, 2)  # [B, H, L]
        conv1 = F.gelu(self.local_conv1(x_conv))
        conv2 = F.gelu(self.local_conv2(x_conv))
        conv3 = F.gelu(self.local_conv3(x_conv))
        
        # Concatenate and gate
        conv_cat = torch.cat([conv1, conv2, conv3], dim=1).transpose(1, 2)  # [B, L, H*3]
        gate = self.conv_gate(conv_cat)  # [B, L, H]
        conv_out = self.conv_transform(conv_cat)  # [B, L, H]
        
        # Gated combination
        x = x + gate * conv_out
        
        # Create attention mask for transformer
        if attention_mask is not None:
            # Convert to transformer format (True = masked)
            src_key_padding_mask = ~attention_mask.bool()
        else:
            src_key_padding_mask = None
        
        # Global context via transformer
        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)
        
        # Project to concept space
        concept_embeddings = self.concept_projection(x)
        
        # Segment boundary detection
        segment_scores = self.segment_head(x).squeeze(-1)
        
        return concept_embeddings, segment_scores
    
    def encode_string(self, text, max_length=None):
        """Convenience method to encode a string directly"""
        # Convert string to character IDs
        char_ids = [ord(c) % self.max_chars for c in text]
        
        if max_length is not None:
            char_ids = char_ids[:max_length]
            # Pad if needed
            if len(char_ids) < max_length:
                char_ids = char_ids + [0] * (max_length - len(char_ids))
        
        char_ids = torch.tensor([char_ids], device=self.device)
        
        with torch.no_grad():
            concept_emb, segments = self.forward(char_ids)
        
        return concept_emb, segments
    
    def extract_segments(self, text, threshold=0.5):
        """Extract concept segments from text based on learned boundaries"""
        concept_emb, segment_scores = self.encode_string(text, max_length=len(text))
        
        # Find segment boundaries
        boundaries = (segment_scores[0] > threshold).cpu().numpy()
        
        # Extract segments
        segments = []
        current_start = 0
        
        for i, is_boundary in enumerate(boundaries):
            if is_boundary and i > current_start:
                segments.append(text[current_start:i])
                current_start = i
        
        # Add final segment
        if current_start < len(text):
            segments.append(text[current_start:])
        
        return segments


###########################################
# GROWABLE TRANSFORMER LAYER
###########################################

class GrowableTransformerLayer(nn.Module):
    """
    Self-evolving transformer layer with:
    - Dynamic dimension growth
    - Usage-based adaptation
    - Memory-efficient attention
    - Cross-modality support
    """
    
    def __init__(self, hidden_dim, num_heads=16, ff_dim=None, dropout=0.1,
                 use_memory_efficient_attention=True, layer_index=0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.ff_dim = ff_dim or hidden_dim * 4
        self.layer_index = layer_index
        self.use_memory_efficient_attention = use_memory_efficient_attention
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        # Multi-head self-attention
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Feed-forward network
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, self.ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.ff_dim, hidden_dim),
            nn.Dropout(dropout)
        )
        
        # Dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        # Usage tracking for growth decisions
        self.register_buffer("usage_count", torch.tensor(0.0))
        self.register_buffer("total_attention_entropy", torch.tensor(0.0))
        self.register_buffer("activation_magnitude", torch.tensor(0.0))
        
        # Adaptive gate - learns when to apply this layer
        self.layer_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()
        )
        
        # Cross-attention for multimodal fusion (optional)
        self.cross_attn = None
        self.cross_norm = None
        
    def enable_cross_attention(self, cross_dim=None):
        """Enable cross-attention for multimodal inputs"""
        cross_dim = cross_dim or self.hidden_dim
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.hidden_dim,
            num_heads=self.num_heads,
            kdim=cross_dim,
            vdim=cross_dim,
            batch_first=True
        )
        self.cross_norm = nn.LayerNorm(self.hidden_dim)
        
    def _attention(self, q, k, v, mask=None):
        """Compute scaled dot-product attention"""
        batch_size, seq_len, _ = q.shape
        
        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        scale = math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) / scale
        
        # Apply mask
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        
        # Track attention entropy for usage statistics
        if self.training:
            with torch.no_grad():
                # Calculate entropy of attention distribution
                entropy = -torch.sum(attn_weights * torch.log(attn_weights + 1e-10), dim=-1)
                self.total_attention_entropy += entropy.mean()
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)
        
        # Reshape back
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_dim)
        
        return attn_output, attn_weights
    
    def forward(self, x, attention_mask=None, cross_input=None):
        """
        Forward pass with optional cross-attention.
        
        Args:
            x: [batch_size, seq_len, hidden_dim]
            attention_mask: [batch_size, seq_len, seq_len] or [batch_size, 1, seq_len]
            cross_input: [batch_size, cross_len, cross_dim] - For cross-attention
            
        Returns:
            output: [batch_size, seq_len, hidden_dim]
            layer_stats: Dict with layer statistics
        """
        # Track usage
        if self.training:
            self.usage_count += 1
        
        # Calculate layer gate
        gate_input = x.mean(dim=1)  # [B, H]
        gate = self.layer_gate(gate_input).unsqueeze(1)  # [B, 1, 1]
        
        # Pre-norm for self-attention
        normed = self.norm1(x)
        
        # Compute Q, K, V
        q = self.q_proj(normed)
        k = self.k_proj(normed)
        v = self.v_proj(normed)
        
        # Self-attention
        attn_out, attn_weights = self._attention(q, k, v, attention_mask)
        attn_out = self.out_proj(attn_out)
        
        # Residual connection with gate
        x = x + gate * self.resid_dropout(attn_out)
        
        # Cross-attention if enabled and input provided
        if self.cross_attn is not None and cross_input is not None:
            cross_normed = self.cross_norm(x)
            cross_out, _ = self.cross_attn(cross_normed, cross_input, cross_input)
            x = x + gate * self.resid_dropout(cross_out)
        
        # Feed-forward
        normed = self.norm2(x)
        ff_out = self.ff(normed)
        x = x + gate * ff_out
        
        # Track activation magnitude
        if self.training:
            with torch.no_grad():
                self.activation_magnitude += x.abs().mean()
        
        # Compile statistics
        layer_stats = {
            "gate_value": gate.mean().item(),
            "usage_count": self.usage_count.item(),
            "avg_attention_entropy": (self.total_attention_entropy / max(self.usage_count, 1)).item(),
            "avg_activation": (self.activation_magnitude / max(self.usage_count, 1)).item()
        }
        
        return x, layer_stats
    
    def get_usage_score(self):
        """Calculate how much this layer is being used"""
        if self.usage_count == 0:
            return 0.0
            
        # Combine metrics into usage score
        entropy_score = self.total_attention_entropy / self.usage_count
        activation_score = self.activation_magnitude / self.usage_count
        
        # Higher entropy = more distributed attention = more useful
        # Higher activation = more signal passing through
        usage_score = 0.5 * torch.sigmoid(entropy_score) + 0.5 * torch.sigmoid(activation_score)
        
        return usage_score.item()
    
    def reset_stats(self):
        """Reset usage statistics"""
        self.usage_count.zero_()
        self.total_attention_entropy.zero_()
        self.activation_magnitude.zero_()
    
    def grow(self, new_hidden_dim, new_ff_dim=None):
        """Grow the layer to larger dimensions"""
        if new_hidden_dim <= self.hidden_dim:
            return False
            
        new_ff_dim = new_ff_dim or new_hidden_dim * 4
        device = self.q_proj.weight.device
        dtype = self.q_proj.weight.dtype
        
        # Grow projections
        for proj_name in ['q_proj', 'k_proj', 'v_proj', 'out_proj']:
            old_proj = getattr(self, proj_name)
            new_proj = nn.Linear(new_hidden_dim, new_hidden_dim, device=device, dtype=dtype)
            
            with torch.no_grad():
                # Copy existing weights
                new_proj.weight[:self.hidden_dim, :self.hidden_dim].copy_(old_proj.weight)
                new_proj.bias[:self.hidden_dim].copy_(old_proj.bias)
                
            setattr(self, proj_name, new_proj)
        
        # Grow layer norms
        for norm_name in ['norm1', 'norm2']:
            old_norm = getattr(self, norm_name)
            new_norm = nn.LayerNorm(new_hidden_dim, device=device, dtype=dtype)
            
            with torch.no_grad():
                new_norm.weight[:self.hidden_dim].copy_(old_norm.weight)
                new_norm.bias[:self.hidden_dim].copy_(old_norm.bias)
                
            setattr(self, norm_name, new_norm)
        
        # Grow feed-forward
        old_ff = self.ff
        new_ff = nn.Sequential(
            nn.Linear(new_hidden_dim, new_ff_dim, device=device, dtype=dtype),
            nn.GELU(),
            nn.Dropout(old_ff[2].p),
            nn.Linear(new_ff_dim, new_hidden_dim, device=device, dtype=dtype),
            nn.Dropout(old_ff[4].p)
        )
        
        with torch.no_grad():
            # Copy first linear
            new_ff[0].weight[:self.ff_dim, :self.hidden_dim].copy_(old_ff[0].weight)
            new_ff[0].bias[:self.ff_dim].copy_(old_ff[0].bias)
            # Copy second linear  
            new_ff[3].weight[:self.hidden_dim, :self.ff_dim].copy_(old_ff[3].weight)
            new_ff[3].bias[:self.hidden_dim].copy_(old_ff[3].bias)
        
        self.ff = new_ff
        
        # Grow layer gate
        old_gate = self.layer_gate
        new_gate = nn.Sequential(
            nn.Linear(new_hidden_dim, new_hidden_dim // 4, device=device, dtype=dtype),
            nn.GELU(),
            nn.Linear(new_hidden_dim // 4, 1, device=device, dtype=dtype),
            nn.Sigmoid()
        )
        
        with torch.no_grad():
            old_hidden_4 = self.hidden_dim // 4
            new_hidden_4 = new_hidden_dim // 4
            new_gate[0].weight[:old_hidden_4, :self.hidden_dim].copy_(old_gate[0].weight)
            new_gate[0].bias[:old_hidden_4].copy_(old_gate[0].bias)
            new_gate[2].weight[:, :old_hidden_4].copy_(old_gate[2].weight)
            new_gate[2].bias.copy_(old_gate[2].bias)
        
        self.layer_gate = new_gate
        
        # Update dimensions
        self.hidden_dim = new_hidden_dim
        self.head_dim = new_hidden_dim // self.num_heads
        self.ff_dim = new_ff_dim
        
        return True


###########################################
# GROWABLE TRANSFORMER BACKBONE
###########################################

class GrowableTransformerBackbone(nn.Module):
    """
    The neural backbone of SAM - a self-evolving transformer architecture.
    
    Features:
    - Dynamic layer addition/removal based on usage
    - Dimension growth for increased capacity
    - Memory-efficient processing
    - Gradient checkpointing support
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_dim = config.initial_hidden_dim
        self.num_layers = config.initial_num_layers
        self.max_hidden_dim = config.max_hidden_dim
        self.max_num_layers = config.max_num_layers
        
        # Input projection from concept space
        self.input_projection = nn.Linear(config.concept_dim, self.hidden_dim)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            GrowableTransformerLayer(
                hidden_dim=self.hidden_dim,
                num_heads=16,
                dropout=0.1,
                layer_index=i
            )
            for i in range(self.num_layers)
        ])
        
        # Final layer norm
        self.final_norm = nn.LayerNorm(self.hidden_dim)
        
        # Output projection back to concept space
        self.output_projection = nn.Linear(self.hidden_dim, config.concept_dim)
        
        # Growth tracking
        self.growth_history = []
        self.last_growth_step = 0
        
        # Gradient checkpointing
        self.gradient_checkpointing = config.gradient_checkpointing
        
    def _create_causal_mask(self, seq_len, device):
        """Create causal attention mask"""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask
    
    def forward(self, concept_embeddings, attention_mask=None, cross_inputs=None):
        """
        Forward pass through the transformer backbone.
        
        Args:
            concept_embeddings: [batch_size, seq_len, concept_dim]
            attention_mask: [batch_size, seq_len] - 1 for valid, 0 for padding
            cross_inputs: Optional dict of cross-attention inputs per layer
            
        Returns:
            output: [batch_size, seq_len, concept_dim]
            layer_stats: List of per-layer statistics
        """
        batch_size, seq_len, _ = concept_embeddings.shape
        device = concept_embeddings.device
        
        # Project to hidden dimension
        x = self.input_projection(concept_embeddings)
        
        # Create attention mask
        causal_mask = self._create_causal_mask(seq_len, device)
        
        if attention_mask is not None:
            # Expand padding mask and combine with causal mask
            padding_mask = attention_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
            padding_mask = padding_mask.expand(-1, self.layers[0].num_heads, seq_len, -1)
            combined_mask = causal_mask.unsqueeze(0) + (1 - padding_mask) * float('-inf')
        else:
            combined_mask = causal_mask.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Pass through layers
        layer_stats = []
        for i, layer in enumerate(self.layers):
            cross_input = cross_inputs.get(i) if cross_inputs else None
            
            if self.gradient_checkpointing and self.training:
                x, stats = torch.utils.checkpoint.checkpoint(
                    layer, x, combined_mask, cross_input,
                    use_reentrant=False
                )
            else:
                x, stats = layer(x, combined_mask, cross_input)
            
            layer_stats.append(stats)
        
        # Final norm and projection
        x = self.final_norm(x)
        output = self.output_projection(x)
        
        return output, layer_stats
    
    def evaluate_growth_need(self):
        """Evaluate if the backbone needs to grow"""
        # Check layer usage
        usage_scores = [layer.get_usage_score() for layer in self.layers]
        avg_usage = sum(usage_scores) / len(usage_scores)
        
        # Check if most layers are highly utilized (need more capacity)
        high_usage_count = sum(1 for score in usage_scores if score > 0.8)
        need_more_layers = high_usage_count > len(self.layers) * 0.7
        
        # Check if any layers are underutilized (can be pruned)
        low_usage_count = sum(1 for score in usage_scores if score < 0.2)
        can_prune_layers = low_usage_count > 0 and len(self.layers) > 4
        
        return {
            "avg_usage": avg_usage,
            "need_more_layers": need_more_layers,
            "can_prune_layers": can_prune_layers,
            "low_usage_layers": [i for i, s in enumerate(usage_scores) if s < 0.2],
            "high_usage_layers": [i for i, s in enumerate(usage_scores) if s > 0.8]
        }
    
    def add_layer(self):
        """Add a new transformer layer"""
        if len(self.layers) >= self.max_num_layers:
            return False
            
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        
        new_layer = GrowableTransformerLayer(
            hidden_dim=self.hidden_dim,
            num_heads=16,
            dropout=0.1,
            layer_index=len(self.layers)
        ).to(device=device, dtype=dtype)
        
        self.layers.append(new_layer)
        self.num_layers = len(self.layers)
        
        self.growth_history.append({
            "type": "add_layer",
            "new_layer_count": self.num_layers,
            "timestamp": time.time()
        })
        
        return True
    
    def remove_layer(self, layer_index):
        """Remove an underutilized layer"""
        if len(self.layers) <= 4:  # Minimum layers
            return False
            
        if 0 <= layer_index < len(self.layers):
            del self.layers[layer_index]
            self.num_layers = len(self.layers)
            
            # Update layer indices
            for i, layer in enumerate(self.layers):
                layer.layer_index = i
            
            self.growth_history.append({
                "type": "remove_layer",
                "removed_index": layer_index,
                "new_layer_count": self.num_layers,
                "timestamp": time.time()
            })
            
            return True
        return False
    
    def grow_dimensions(self, growth_factor=1.2):
        """Grow all dimensions by the specified factor"""
        new_hidden_dim = int(self.hidden_dim * growth_factor)
        new_hidden_dim = min(new_hidden_dim, self.max_hidden_dim)
        
        if new_hidden_dim <= self.hidden_dim:
            return False
        
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        
        # Grow input projection
        old_input = self.input_projection
        new_input = nn.Linear(self.config.concept_dim, new_hidden_dim, device=device, dtype=dtype)
        with torch.no_grad():
            new_input.weight[:self.hidden_dim, :].copy_(old_input.weight)
            new_input.bias[:self.hidden_dim].copy_(old_input.bias)
        self.input_projection = new_input
        
        # Grow output projection
        old_output = self.output_projection
        new_output = nn.Linear(new_hidden_dim, self.config.concept_dim, device=device, dtype=dtype)
        with torch.no_grad():
            new_output.weight[:, :self.hidden_dim].copy_(old_output.weight)
            new_output.bias.copy_(old_output.bias)
        self.output_projection = new_output
        
        # Grow final norm
        new_norm = nn.LayerNorm(new_hidden_dim, device=device, dtype=dtype)
        with torch.no_grad():
            new_norm.weight[:self.hidden_dim].copy_(self.final_norm.weight)
            new_norm.bias[:self.hidden_dim].copy_(self.final_norm.bias)
        self.final_norm = new_norm
        
        # Grow all layers
        for layer in self.layers:
            layer.grow(new_hidden_dim)
        
        old_dim = self.hidden_dim
        self.hidden_dim = new_hidden_dim
        
        self.growth_history.append({
            "type": "grow_dimensions",
            "old_dim": old_dim,
            "new_dim": new_hidden_dim,
            "timestamp": time.time()
        })
        
        return True
    
    def reset_all_stats(self):
        """Reset usage statistics for all layers"""
        for layer in self.layers:
            layer.reset_stats()


###########################################
# CONSCIOUSNESS MODULE
###########################################

class ConsciousnessModule(nn.Module):
    """
    Self-awareness and metacognition module for SAM.
    
    Implements:
    - Self-modeling: SAM's model of its own cognitive state
    - Uncertainty estimation: Knowing what it doesn't know
    - Attention over attention: Meta-awareness of focus
    - Emotional valence: Affect-like signals for learning
    """
    
    def __init__(self, concept_dim=1536, consciousness_dim=256, num_heads=8):
        super().__init__()
        self.concept_dim = concept_dim
        self.consciousness_dim = consciousness_dim
        
        # Self-model encoder - creates a representation of current state
        self.self_model_encoder = nn.Sequential(
            nn.Linear(concept_dim, consciousness_dim * 2),
            nn.LayerNorm(consciousness_dim * 2),
            nn.GELU(),
            nn.Linear(consciousness_dim * 2, consciousness_dim),
            nn.LayerNorm(consciousness_dim)
        )
        
        # Uncertainty estimator
        self.uncertainty_head = nn.Sequential(
            nn.Linear(consciousness_dim, consciousness_dim // 2),
            nn.GELU(),
            nn.Linear(consciousness_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Meta-attention - attention over attention patterns
        self.meta_attention = nn.MultiheadAttention(
            embed_dim=consciousness_dim,
            num_heads=num_heads,
            batch_first=True
        )
        
        # Emotional valence estimator
        self.valence_estimator = nn.Sequential(
            nn.Linear(consciousness_dim * 2, consciousness_dim),
            nn.GELU(),
            nn.Linear(consciousness_dim, 3)  # Positive, negative, neutral
        )
        
        # Arousal estimator (engagement/salience)
        self.arousal_estimator = nn.Sequential(
            nn.Linear(consciousness_dim, consciousness_dim // 2),
            nn.GELU(),
            nn.Linear(consciousness_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Self-consistency checker
        self.consistency_checker = nn.Sequential(
            nn.Linear(consciousness_dim * 2, consciousness_dim),
            nn.GELU(),
            nn.Linear(consciousness_dim, 1),
            nn.Sigmoid()
        )
        
        # Persistent self-state
        self.register_buffer("self_state", torch.zeros(1, consciousness_dim))
        self.register_buffer("mood_state", torch.zeros(3))  # Running average of valence
        self.register_buffer("confidence_baseline", torch.tensor(0.5))
        
        # History tracking
        self.state_history = deque(maxlen=100)
        self.uncertainty_history = deque(maxlen=100)
        
    def forward(self, hidden_states, attention_patterns=None, previous_state=None):
        """
        Generate consciousness signals from current processing state.
        
        Args:
            hidden_states: [batch_size, seq_len, concept_dim] - Current processing state
            attention_patterns: Optional attention weights from transformer
            previous_state: Previous consciousness state for consistency checking
            
        Returns:
            consciousness_state: Dict with consciousness signals
        """
        batch_size = hidden_states.shape[0]
        device = hidden_states.device
        
        # Create self-model from current state
        state_summary = hidden_states.mean(dim=1)  # [B, concept_dim]
        self_model = self.self_model_encoder(state_summary)  # [B, consciousness_dim]
        
        # Estimate uncertainty
        uncertainty = self.uncertainty_head(self_model).squeeze(-1)  # [B]
        
        # Meta-attention over hidden states
        consciousness_query = self_model.unsqueeze(1)  # [B, 1, consciousness_dim]
        hidden_projected = self.self_model_encoder(hidden_states)  # [B, L, consciousness_dim]
        
        meta_attended, meta_weights = self.meta_attention(
            consciousness_query, hidden_projected, hidden_projected
        )
        meta_attended = meta_attended.squeeze(1)  # [B, consciousness_dim]
        
        # Estimate emotional valence
        valence_input = torch.cat([self_model, meta_attended], dim=-1)
        valence_logits = self.valence_estimator(valence_input)  # [B, 3]
        valence = F.softmax(valence_logits, dim=-1)
        
        # Estimate arousal
        arousal = self.arousal_estimator(meta_attended).squeeze(-1)  # [B]
        
        # Check consistency with previous state
        if previous_state is not None:
            prev_self_model = previous_state.get("self_model", self_model)
            consistency_input = torch.cat([self_model, prev_self_model], dim=-1)
            consistency = self.consistency_checker(consistency_input).squeeze(-1)
        else:
            consistency = torch.ones(batch_size, device=device)
        
        # Update persistent state (exponential moving average)
        with torch.no_grad():
            self.self_state = 0.9 * self.self_state + 0.1 * self_model.mean(dim=0, keepdim=True)
            self.mood_state = 0.95 * self.mood_state + 0.05 * valence.mean(dim=0)
            
            # Track history
            self.state_history.append(self_model.detach().cpu())
            self.uncertainty_history.append(uncertainty.mean().item())
        
        return {
            "self_model": self_model,
            "uncertainty": uncertainty,
            "valence": valence,
            "arousal": arousal,
            "consistency": consistency,
            "meta_attention_weights": meta_weights,
            "persistent_self": self.self_state,
            "mood": self.mood_state
        }
    
    def get_confidence(self, uncertainty=None):
        """Convert uncertainty to confidence score"""
        if uncertainty is None:
            uncertainty = torch.tensor(sum(self.uncertainty_history) / max(len(self.uncertainty_history), 1))
        return 1.0 - uncertainty
    
    def should_express_uncertainty(self, threshold=0.3):
        """Determine if SAM should express uncertainty in output"""
        recent_uncertainty = sum(list(self.uncertainty_history)[-10:]) / max(len(list(self.uncertainty_history)[-10:]), 1)
        return recent_uncertainty > threshold
    
    def get_emotional_context(self):
        """Get current emotional context as string descriptor"""
        mood = self.mood_state.cpu().numpy()
        
        if mood[0] > mood[1] and mood[0] > mood[2]:
            return "positive"
        elif mood[1] > mood[0] and mood[1] > mood[2]:
            return "negative"
        else:
            return "neutral"
    
    def reset(self):
        """Reset consciousness state"""
        self.self_state.zero_()
        self.mood_state.zero_()
        self.mood_state[2] = 1.0  # Start neutral
        self.state_history.clear()
        self.uncertainty_history.clear()


###########################################
# HIVE MIND CLIENT
###########################################

class HiveMindClient:
    """
    Client for distributed knowledge synchronization across SAM instances.
    
    Enables:
    - Concept sharing between instances
    - Pattern synchronization
    - Collective learning
    - Federated model updates
    """
    
    def __init__(self, config, identity=None):
        self.config = config
        self.identity = identity or str(uuid.uuid4())[:8]
        self.server_url = config.hive_server_url
        self.auth_key = config.hive_auth_key
        self.compression_level = config.hive_compression_level
        
        # Sync tracking
        self.last_sync_time = 0
        self.sync_interval = config.hive_sync_interval_seconds
        self.pending_concepts = []
        self.pending_patterns = []
        
        # Connection state
        self.connected = False
        self.websocket = None
        
        # Stats
        self.concepts_sent = 0
        self.concepts_received = 0
        self.patterns_sent = 0
        self.patterns_received = 0
        
        # Async event loop
        self.loop = None
        self.sync_task = None
        
    async def connect(self):
        """Establish connection to hive mind server"""
        if not self.server_url:
            logger.warning("No hive mind server URL configured")
            return False
            
        try:
            self.websocket = await websockets.connect(
                self.server_url,
                extra_headers={"Authorization": f"Bearer {self.auth_key}"}
            )
            
            # Send registration
            await self.websocket.send(json.dumps({
                "type": "register",
                "identity": self.identity,
                "capabilities": ["concepts", "patterns", "thoughts"]
            }))
            
            response = await self.websocket.recv()
            data = json.loads(response)
            
            if data.get("status") == "registered":
                self.connected = True
                logger.info(f"Connected to hive mind as {self.identity}")
                return True
            else:
                logger.error(f"Hive mind registration failed: {data}")
                return False
                
        except Exception as e:
            logger.error(f"Failed to connect to hive mind: {e}")
            return False
    
    async def disconnect(self):
        """Disconnect from hive mind server"""
        if self.websocket:
            await self.websocket.close()
            self.connected = False
            logger.info("Disconnected from hive mind")
    
    def _compress_data(self, data):
        """Compress data for transmission"""
        json_bytes = json.dumps(data).encode('utf-8')
        compressed = zlib.compress(json_bytes, level=self.compression_level)
        return base64.b64encode(compressed).decode('ascii')
    
    def _decompress_data(self, compressed_str):
        """Decompress received data"""
        compressed = base64.b64decode(compressed_str)
        json_bytes = zlib.decompress(compressed)
        return json.loads(json_bytes.decode('utf-8'))
    
    async def sync_concepts(self, concept_bank):
        """Synchronize concepts with hive mind"""
        if not self.connected:
            return {"sent": 0, "received": 0}
            
        try:
            # Get concepts to sync
            concepts_to_send = concept_bank.get_concepts_for_sync(
                limit=self.config.hive_sync_concept_limit
            )
            
            if concepts_to_send:
                # Compress and send
                payload = self._compress_data({
                    "type": "concepts",
                    "origin": self.identity,
                    "concepts": concepts_to_send
                })
                
                await self.websocket.send(json.dumps({
                    "type": "sync_concepts",
                    "payload": payload
                }))
                
                self.concepts_sent += len(concepts_to_send)
                
                # Mark as synced
                concept_ids = [c["local_id"] for c in concepts_to_send]
                concept_bank.mark_concepts_synced(concept_ids)
            
            # Request concepts from hive
            await self.websocket.send(json.dumps({
                "type": "request_concepts",
                "limit": self.config.hive_sync_concept_limit
            }))
            
            # Receive response
            response = await asyncio.wait_for(self.websocket.recv(), timeout=10)
            data = json.loads(response)
            
            if data.get("type") == "concepts" and data.get("payload"):
                hive_concepts = self._decompress_data(data["payload"])
                origin_id = data.get("origin", "hive")
                
                # Integrate received concepts
                integrated, updated = concept_bank.integrate_hive_concepts(
                    hive_concepts.get("concepts", []),
                    origin_id
                )
                
                self.concepts_received += integrated + updated
                
                return {"sent": len(concepts_to_send), "received": integrated + updated}
            
            return {"sent": len(concepts_to_send) if concepts_to_send else 0, "received": 0}
            
        except asyncio.TimeoutError:
            logger.warning("Hive mind sync timeout")
            return {"sent": 0, "received": 0}
        except Exception as e:
            logger.error(f"Hive mind sync error: {e}")
            return {"sent": 0, "received": 0}
    
    async def sync_patterns(self, pattern_memory):
        """Synchronize patterns with hive mind"""
        if not self.connected:
            return {"sent": 0, "received": 0}
            
        try:
            # Get patterns to sync
            patterns_to_send = pattern_memory.get_patterns_for_sync(limit=500)
            
            if patterns_to_send:
                payload = self._compress_data({
                    "type": "patterns",
                    "origin": self.identity,
                    "patterns": patterns_to_send
                })
                
                await self.websocket.send(json.dumps({
                    "type": "sync_patterns",
                    "payload": payload
                }))
                
                self.patterns_sent += len(patterns_to_send)
                pattern_memory.mark_patterns_synced([p["pattern"] for p in patterns_to_send])
            
            # Request patterns from hive
            await self.websocket.send(json.dumps({
                "type": "request_patterns",
                "limit": 500
            }))
            
            response = await asyncio.wait_for(self.websocket.recv(), timeout=10)
            data = json.loads(response)
            
            if data.get("type") == "patterns" and data.get("payload"):
                hive_patterns = self._decompress_data(data["payload"])
                origin_id = data.get("origin", "hive")
                
                integrated, updated = pattern_memory.integrate_patterns_from_hive(
                    hive_patterns.get("patterns", []),
                    origin_id
                )
                
                self.patterns_received += integrated + updated
                return {"sent": len(patterns_to_send), "received": integrated + updated}
            
            return {"sent": len(patterns_to_send) if patterns_to_send else 0, "received": 0}
            
        except Exception as e:
            logger.error(f"Pattern sync error: {e}")
            return {"sent": 0, "received": 0}
    
    async def share_thought(self, thought_vector, metadata=None):
        """Share a significant thought with the hive"""
        if not self.connected:
            return False
            
        try:
            payload = {
                "type": "thought",
                "origin": self.identity,
                "thought": thought_vector.cpu().numpy().tolist(),
                "metadata": metadata or {}
            }
            
            await self.websocket.send(json.dumps({
                "type": "share_thought",
                "payload": self._compress_data(payload)
            }))
            
            return True
        except Exception as e:
            logger.error(f"Failed to share thought: {e}")
            return False
    
    def get_stats(self):
        """Get synchronization statistics"""
        return {
            "connected": self.connected,
            "identity": self.identity,
            "concepts_sent": self.concepts_sent,
            "concepts_received": self.concepts_received,
            "patterns_sent": self.patterns_sent,
            "patterns_received": self.patterns_received,
            "last_sync": self.last_sync_time
        }


###########################################
# DREAM CONSOLIDATOR
###########################################

class DreamConsolidator:
    """
    Offline learning and memory consolidation system.
    
    Implements:
    - Experience replay
    - Memory consolidation
    - Pattern extraction
    - Concept reinforcement
    """
    
    def __init__(self, config, sam_model):
        self.config = config
        self.sam = sam_model
        
        # Experience buffer
        self.experience_buffer = deque(maxlen=10000)
        
        # Dream state
        self.is_dreaming = False
        self.dream_thread = None
        self.stop_dreaming = threading.Event()
        
        # Statistics
        self.dreams_completed = 0
        self.concepts_reinforced = 0
        self.patterns_discovered = 0
        
    def add_experience(self, input_text, output_text, feedback=None, importance=1.0):
        """Add an experience for later replay"""
        self.experience_buffer.append({
            "input": input_text,
            "output": output_text,
            "feedback": feedback,
            "importance": importance,
            "timestamp": time.time()
        })
    
    def _sample_experiences(self, batch_size):
        """Sample experiences with importance weighting"""
        if len(self.experience_buffer) < batch_size:
            return list(self.experience_buffer)
        
        # Calculate sampling weights based on importance and recency
        weights = []
        current_time = time.time()
        
        for exp in self.experience_buffer:
            recency_factor = math.exp(-(current_time - exp["timestamp"]) / 3600)  # Decay over 1 hour
            weight = exp["importance"] * (0.5 + 0.5 * recency_factor)
            weights.append(weight)
        
        # Normalize weights
        total_weight = sum(weights)
        weights = [w / total_weight for w in weights]
        
        # Sample
        indices = random.choices(range(len(self.experience_buffer)), weights=weights, k=batch_size)
        return [self.experience_buffer[i] for i in indices]
    
    def _dream_cycle(self):
        """Execute a single dream cycle"""
        if not self.experience_buffer:
            return None
            
        # Sample experiences
        batch = self._sample_experiences(self.config.dream_batch_size)
        
        results = {
            "experiences_replayed": len(batch),
            "concepts_updated": 0,
            "patterns_found": 0
        }
        
        # Process each experience
        for exp in batch:
            try:
                # Re-encode the input to reinforce concept formation
                input_text = exp["input"]
                
                # Get concept embeddings (this reinforces frequently seen concepts)
                with torch.no_grad():
                    concept_ids = self.sam.encode_text(input_text)
                    for cid in concept_ids:
                        if isinstance(cid, int):
                            self.sam.concept_bank.update_concept_usage(cid, register_for_sync=False)
                            results["concepts_updated"] += 1
                
                # Extract patterns from the text
                patterns = self.sam.pattern_memory.extract_patterns(input_text)
                results["patterns_found"] += len(patterns)
                
            except Exception as e:
                logger.warning(f"Dream cycle error: {e}")
                continue
        
        return results
    
    def _dream_loop(self):
        """Main dreaming loop"""
        logger.info("Dream consolidation started")
        
        while not self.stop_dreaming.is_set():
            if self.experience_buffer:
                cycle_result = self._dream_cycle()
                if cycle_result:
                    self.dreams_completed += 1
                    self.concepts_reinforced += cycle_result["concepts_updated"]
                    self.patterns_discovered += cycle_result["patterns_found"]
            
            # Wait for next cycle
            self.stop_dreaming.wait(self.config.dream_cycle_minutes * 60)
        
        logger.info("Dream consolidation stopped")
    
    def start_dreaming(self):
        """Start the dream consolidation process"""
        if self.is_dreaming:
            return False
            
        self.stop_dreaming.clear()
        self.dream_thread = threading.Thread(target=self._dream_loop, daemon=True)
        self.dream_thread.start()
        self.is_dreaming = True
        return True
    
    def stop_dreaming_process(self):
        """Stop the dream consolidation process"""
        if not self.is_dreaming:
            return False
            
        self.stop_dreaming.set()
        if self.dream_thread:
            self.dream_thread.join(timeout=5)
        self.is_dreaming = False
        return True
    
    def force_consolidation(self, num_cycles=10):
        """Force immediate consolidation (blocking)"""
        results = {
            "cycles": num_cycles,
            "total_concepts": 0,
            "total_patterns": 0
        }
        
        for _ in range(num_cycles):
            cycle_result = self._dream_cycle()
            if cycle_result:
                results["total_concepts"] += cycle_result["concepts_updated"]
                results["total_patterns"] += cycle_result["patterns_found"]
        
        return results
    
    def get_stats(self):
        """Get dream consolidation statistics"""
        return {
            "is_dreaming": self.is_dreaming,
            "buffer_size": len(self.experience_buffer),
            "dreams_completed": self.dreams_completed,
            "concepts_reinforced": self.concepts_reinforced,
            "patterns_discovered": self.patterns_discovered
        }


###########################################
# OUTPUT DECODER
###########################################

class OutputDecoder(nn.Module):
    """
    Decodes concept space back to character sequences.
    The inverse of CharacterEncoder.
    """
    
    def __init__(self, concept_dim=1536, hidden_dim=512, vocab_size=256, num_layers=4,
                 num_heads=8, dropout=0.1):
        super().__init__()
        self.concept_dim = concept_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        
        # Project from concept space
        self.concept_projection = nn.Sequential(
            nn.Linear(concept_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # Positional encoding
        self.register_buffer("position_encoding", self._create_position_encoding(16384, hidden_dim))
        
        # Transformer decoder layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Character prediction head
        self.char_head = nn.Linear(hidden_dim, vocab_size)
        
        # Special tokens
        self.bos_embedding = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.eos_token = vocab_size - 1  # Last token is EOS
        
    def _create_position_encoding(self, max_len, d_model):
        """Create sinusoidal position encoding"""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)
    
    def forward(self, concept_embeddings, target_chars=None, max_length=512):
        """
        Decode concept embeddings to characters.
        
        Args:
            concept_embeddings: [batch_size, seq_len, concept_dim]
            target_chars: [batch_size, target_len] - For teacher forcing
            max_length: Maximum output length for generation
            
        Returns:
            char_logits: [batch_size, output_len, vocab_size]
        """
        batch_size = concept_embeddings.shape[0]
        device = concept_embeddings.device
        
        # Project concepts to hidden space (encoder output)
        memory = self.concept_projection(concept_embeddings)
        
        if target_chars is not None:
            # Teacher forcing mode
            target_len = target_chars.shape[1]
            
            # Create target embeddings
            # Use a simple embedding for characters during decoding
            target_emb = torch.zeros(batch_size, target_len, self.hidden_dim, device=device)
            for i in range(target_len):
                char_idx = target_chars[:, i:i+1]  # [B, 1]
                # Simple one-hot style embedding
                one_hot = F.one_hot(char_idx.squeeze(-1), self.vocab_size).float()
                target_emb[:, i, :self.vocab_size] = one_hot
            
            # Add positional encoding
            target_emb = target_emb + self.position_encoding[:, :target_len, :]
            
            # Create causal mask
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(target_len, device=device)
            
            # Decode
            decoded = self.transformer(target_emb, memory, tgt_mask=tgt_mask)
            
            # Character logits
            char_logits = self.char_head(decoded)
            
            return char_logits
        else:
            # Autoregressive generation mode
            generated = torch.zeros(batch_size, 1, self.hidden_dim, device=device)
            generated[:, 0:1, :] = self.bos_embedding.expand(batch_size, -1, -1)
            
            output_chars = []
            
            for step in range(max_length):
                # Add positional encoding
                pos_encoded = generated + self.position_encoding[:, :generated.shape[1], :]
                
                # Create causal mask
                tgt_mask = nn.Transformer.generate_square_subsequent_mask(
                    generated.shape[1], device=device
                )
                
                # Decode
                decoded = self.transformer(pos_encoded, memory, tgt_mask=tgt_mask)
                
                # Get logits for last position
                last_logits = self.char_head(decoded[:, -1, :])  # [B, vocab_size]
                
                # Sample or argmax
                next_char = torch.argmax(last_logits, dim=-1)  # [B]
                output_chars.append(next_char)
                
                # Check for EOS
                if (next_char == self.eos_token).all():
                    break
                
                # Create embedding for next step
                next_emb = torch.zeros(batch_size, 1, self.hidden_dim, device=device)
                one_hot = F.one_hot(next_char, self.vocab_size).float()
                next_emb[:, 0, :self.vocab_size] = one_hot
                
                generated = torch.cat([generated, next_emb], dim=1)
            
            # Stack output characters
            output_chars = torch.stack(output_chars, dim=1)  # [B, L]
            
            # Get full logits for the generated sequence
            pos_encoded = generated + self.position_encoding[:, :generated.shape[1], :]
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(
                generated.shape[1], device=device
            )
            decoded = self.transformer(pos_encoded, memory, tgt_mask=tgt_mask)
            char_logits = self.char_head(decoded)
            
            return char_logits, output_chars


###########################################
# MAIN SAM CLASS
###########################################

class SAM(nn.Module):
    """
    Synergistic Autonomous Machine - The Complete Architecture
    
    A revolutionary AI system featuring:
    - No tokenization - pure character-level understanding
    - Dynamic concept formation and vocabulary growth
    - Self-evolving neural architecture
    - Recursive thought processing
    - Distributed hive mind learning
    - Dream-based memory consolidation
    - Self-aware consciousness module
    """
    
    def __init__(self, config=None):
        super().__init__()
        self.config = config or SAMConfig()
        
        # Core memory systems
        self.concept_bank = ConceptMemoryBank(
            concept_dim=self.config.concept_dim,
            initial_size=self.config.concept_memory_size,
            device=self.config.device
        )
        
        self.pattern_memory = PatternMemory(
            capacity=self.config.pattern_memory_capacity,
            min_frequency=self.config.min_segment_frequency
        )
        
        self.temporal_memory = TemporalMemory(
            capacity=self.config.temporal_memory_size,
            vector_dim=self.config.concept_dim,
            device=self.config.device
        )
        
        # Character encoder (input)
        self.char_encoder = CharacterEncoder(
            concept_dim=self.config.concept_dim,
            hidden_dim=self.config.initial_hidden_dim // 3,
            device=self.config.device
        )
        
        # Thought processing
        self.thought_state = ThoughtState(
            concept_dim=self.config.concept_dim,
            thought_dim=self.config.thought_dim,
            max_thought_depth=self.config.max_thought_depth
        )
        
        # Neural backbone
        self.backbone = GrowableTransformerBackbone(self.config)
        
        # Output decoder
        self.decoder = OutputDecoder(
            concept_dim=self.config.concept_dim,
            hidden_dim=self.config.initial_hidden_dim // 3,
            vocab_size=256
        )
        
        # Consciousness module
        self.consciousness = ConsciousnessModule(
            concept_dim=self.config.concept_dim,
            consciousness_dim=self.config.consciousness_dimensions
        )
        
        # Hive mind client (optional)
        self.hive_client = None
        if self.config.hive_enabled:
            self.hive_client = HiveMindClient(
                self.config,
                identity=self.config.hive_identity or str(uuid.uuid4())[:8]
            )
        
        # Dream consolidator
        self.dream_consolidator = None  # Initialized lazily
        
        # Move to device
        self.to(self.config.device)
        
        # Training state
        self.training_step = 0
        self.total_characters_seen = 0
        
        # Generation cache
        self._generation_cache = {}
        
        logger.info(f"SAM initialized with {self._count_parameters():,} parameters")
    
    def _count_parameters(self):
        """Count total trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def encode_text(self, text, return_segments=False):
        """
        Encode raw text into concept space.
        
        Args:
            text: Input string
            return_segments: If True, also return detected segments
            
        Returns:
            concept_ids: List of concept IDs
            concept_embeddings: [1, seq_len, concept_dim]
            segments: (optional) List of detected segments
        """
        # Get character-level encoding
        concept_embeddings, segment_scores = self.char_encoder.encode_string(
            text, max_length=min(len(text), self.config.max_position_embeddings)
        )
        
        # Update pattern memory
        self.pattern_memory.observe_sequence(text)
        
        # Track concepts
        concept_ids = []
        for i, char in enumerate(text[:concept_embeddings.shape[1]]):
            cid = self.concept_bank.find_concept_by_source(char)
            if cid is None:
                cid = self.concept_bank.add_character_concept(char)
            concept_ids.append(cid)
            self.concept_bank.update_concept_usage(cid)
        
        if return_segments:
            segments = self.char_encoder.extract_segments(text)
            return concept_ids, concept_embeddings, segments
        
        return concept_ids, concept_embeddings
    
    def forward(self, input_text, target_text=None, return_consciousness=False):
        """
        Full forward pass.
        
        Args:
            input_text: Input string or batch of strings
            target_text: Target string for training
            return_consciousness: If True, return consciousness signals
            
        Returns:
            output: Model output dict
        """
        # Handle batch or single input
        if isinstance(input_text, str):
            input_text = [input_text]
        
        batch_size = len(input_text)
        device = self.config.device
        
        # Encode all inputs
        all_embeddings = []
        max_len = 0
        
        for text in input_text:
            _, embeddings = self.encode_text(text)
            all_embeddings.append(embeddings)
            max_len = max(max_len, embeddings.shape[1])
        
        # Pad to same length
        padded_embeddings = torch.zeros(batch_size, max_len, self.config.concept_dim, device=device)
        attention_mask = torch.zeros(batch_size, max_len, device=device)
        
        for i, emb in enumerate(all_embeddings):
            seq_len = emb.shape[1]
            padded_embeddings[i, :seq_len] = emb[0]
            attention_mask[i, :seq_len] = 1
        
        # Update thought state
        self.thought_state.update(padded_embeddings)
        
        # Get thought-enhanced embeddings
        thought_output = self.thought_state.get_current_thought()
        
        # Pass through backbone
        backbone_output, layer_stats = self.backbone(padded_embeddings, attention_mask)
        
        # Combine with thought
        combined_output = backbone_output
        if thought_output is not None:
            thought_tensor = torch.tensor(thought_output, device=device).unsqueeze(0).expand(batch_size, -1, -1)
            if thought_tensor.shape[1] < max_len:
                thought_tensor = F.pad(thought_tensor, (0, 0, 0, max_len - thought_tensor.shape[1]))
            combined_output = combined_output + 0.3 * thought_tensor[:, :max_len]
        
        # Consciousness signals
        consciousness_output = None
        if return_consciousness:
            consciousness_output = self.consciousness(combined_output)
        
        # Decode to characters
        if target_text is not None:
            # Training mode with teacher forcing
            target_chars = []
            max_target_len = max(len(t) for t in target_text)
            
            for text in target_text:
                chars = [ord(c) % 256 for c in text]
                chars = chars + [0] * (max_target_len - len(chars))
                target_chars.append(chars)
            
            target_chars = torch.tensor(target_chars, device=device)
            char_logits = self.decoder(combined_output, target_chars)
            
            # Calculate loss
            loss = F.cross_entropy(
                char_logits.view(-1, 256),
                target_chars.view(-1),
                ignore_index=0
            )
            
            return {
                "loss": loss,
                "logits": char_logits,
                "layer_stats": layer_stats,
                "consciousness": consciousness_output
            }
        else:
            # Generation mode
            char_logits, generated_chars = self.decoder(combined_output, max_length=512)
            
            # Decode characters to string
            generated_text = []
            for i in range(batch_size):
                chars = generated_chars[i].cpu().tolist()
                text = ''.join(chr(c) for c in chars if c != 0 and c != 255)
                generated_text.append(text)
            
            return {
                "generated_text": generated_text[0] if len(generated_text) == 1 else generated_text,
                "logits": char_logits,
                "layer_stats": layer_stats,
                "consciousness": consciousness_output
            }
    
    def generate(self, prompt, max_length=512, temperature=0.8, top_p=0.9, top_k=50):
        """
        Generate text from a prompt.
        
        Args:
            prompt: Input prompt string
            max_length: Maximum generation length
            temperature: Sampling temperature
            top_p: Nucleus sampling probability
            top_k: Top-k sampling
            
        Returns:
            generated: Generated text string
        """
        self.eval()
        device = self.config.device
        
        with torch.no_grad():
            # Encode prompt
            _, prompt_embeddings = self.encode_text(prompt)
            
            # Update thought state
            self.thought_state.update(prompt_embeddings)
            
            # Process through backbone
            backbone_output, _ = self.backbone(prompt_embeddings)
            
            # Generate autoregressively
            generated_chars = []
            current_char = ord(prompt[-1]) if prompt else 0
            
            for step in range(max_length):
                # Get decoder output
                char_logits, _ = self.decoder(backbone_output, max_length=1)
                
                # Get logits for next character
                logits = char_logits[0, -1, :] / temperature
                
                # Top-k filtering
                if top_k > 0:
                    indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
                    logits[indices_to_remove] = float('-inf')
                
                # Top-p filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    logits[indices_to_remove] = float('-inf')
                
                # Sample
                # Handle numerical stability - if all logits are -inf, reset to uniform
                if torch.all(logits == float('-inf')) or torch.any(torch.isnan(logits)):
                    logits = torch.zeros_like(logits)
                probs = F.softmax(logits, dim=-1)
                # Clamp to avoid any remaining numerical issues
                probs = torch.clamp(probs, min=1e-8)
                probs = probs / probs.sum()
                next_char = torch.multinomial(probs, num_samples=1).item()
                
                # Check for EOS
                if next_char == 255:
                    break
                
                generated_chars.append(next_char)
                
                # Update embeddings for next step
                new_char_text = chr(next_char) if next_char < 128 else '?'
                new_embeddings, _ = self.char_encoder.encode_string(new_char_text)
                backbone_output = torch.cat([backbone_output, new_embeddings], dim=1)
            
            # Convert to string
            generated_text = ''.join(chr(c) for c in generated_chars if 32 <= c < 127)
            
            return prompt + generated_text
    
    def chat(self, message, system_prompt=None):
        """
        Chat interface for conversational interaction.
        
        Args:
            message: User message
            system_prompt: Optional system instruction
            
        Returns:
            response: Model's response
        """
        # Format input
        if system_prompt:
            full_prompt = f"System: {system_prompt}\nUser: {message}\nAssistant:"
        else:
            full_prompt = f"User: {message}\nAssistant:"
        
        # Generate response
        response = self.generate(full_prompt, max_length=1024)
        
        # Extract assistant's response
        if "Assistant:" in response:
            response = response.split("Assistant:")[-1].strip()
        
        # Add to dream consolidator if available
        if self.dream_consolidator:
            self.dream_consolidator.add_experience(message, response, importance=1.0)
        
        return response
    
    def learn_from_feedback(self, input_text, output_text, feedback_score):
        """
        Learn from human feedback.
        
        Args:
            input_text: Original input
            output_text: Generated output
            feedback_score: Score from -1 (bad) to 1 (good)
        """
        # Update temporal memory with importance based on feedback
        importance = 0.5 + 0.5 * feedback_score
        
        # Encode and store in temporal memory
        _, input_emb = self.encode_text(input_text)
        _, output_emb = self.encode_text(output_text)
        
        # Store the association
        self.temporal_memory.store(
            key_vector=input_emb[0, 0],
            value_vector=output_emb[0, 0],
            metadata={
                "input": input_text[:100],
                "output": output_text[:100],
                "feedback": feedback_score
            },
            importance=importance,
            category="feedback"
        )
        
        # Add to dream consolidator
        if self.dream_consolidator:
            self.dream_consolidator.add_experience(
                input_text, output_text, 
                feedback=feedback_score,
                importance=importance
            )
    
    def trigger_growth_check(self):
        """Check if the model should grow and execute growth if needed"""
        growth_eval = self.backbone.evaluate_growth_need()
        
        results = {"actions": []}
        
        # Add layers if needed
        if growth_eval["need_more_layers"]:
            if self.backbone.add_layer():
                results["actions"].append("added_layer")
                logger.info(f"Added transformer layer. Total: {self.backbone.num_layers}")
        
        # Prune underutilized layers
        if growth_eval["can_prune_layers"]:
            for layer_idx in reversed(growth_eval["low_usage_layers"][:1]):  # Prune one at a time
                if self.backbone.remove_layer(layer_idx):
                    results["actions"].append(f"removed_layer_{layer_idx}")
                    logger.info(f"Removed layer {layer_idx}. Total: {self.backbone.num_layers}")
        
        # Grow dimensions if all layers are heavily used
        if (growth_eval["avg_usage"] > 0.8 and 
            self.backbone.hidden_dim < self.config.max_hidden_dim):
            if self.backbone.grow_dimensions(self.config.growth_factor):
                results["actions"].append("grew_dimensions")
                logger.info(f"Grew dimensions to {self.backbone.hidden_dim}")
        
        # Reset stats after growth check
        self.backbone.reset_all_stats()
        
        return results
    
    def save_checkpoint(self, path):
        """Save full model checkpoint"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        checkpoint = {
            "model_state_dict": self.state_dict(),
            "config": self.config,
            "training_step": self.training_step,
            "total_characters_seen": self.total_characters_seen,
            "backbone_growth_history": self.backbone.growth_history
        }
        
        torch.save(checkpoint, path)
        
        # Save memory systems separately
        concept_path = path.replace(".pt", "_concepts.pt")
        self.concept_bank.save_checkpoint(concept_path)
        
        pattern_path = path.replace(".pt", "_patterns.json")
        self.pattern_memory.save_to_json(pattern_path)
        
        temporal_path = path.replace(".pt", "_temporal.pkl")
        self.temporal_memory.save(temporal_path)
        
        logger.info(f"Saved checkpoint to {path}")
    
    def load_checkpoint(self, path):
        """Load model from checkpoint"""
        checkpoint = torch.load(path, map_location=self.config.device)
        
        self.load_state_dict(checkpoint["model_state_dict"])
        self.training_step = checkpoint.get("training_step", 0)
        self.total_characters_seen = checkpoint.get("total_characters_seen", 0)
        
        # Load memory systems
        concept_path = path.replace(".pt", "_concepts.pt")
        if os.path.exists(concept_path):
            self.concept_bank.load_checkpoint(concept_path)
        
        pattern_path = path.replace(".pt", "_patterns.json")
        if os.path.exists(pattern_path):
            self.pattern_memory.load_from_json(pattern_path)
        
        temporal_path = path.replace(".pt", "_temporal.pkl")
        if os.path.exists(temporal_path):
            self.temporal_memory.load(temporal_path)
        
        logger.info(f"Loaded checkpoint from {path}")
    
    def get_stats(self):
        """Get comprehensive model statistics"""
        return {
            "parameters": self._count_parameters(),
            "hidden_dim": self.backbone.hidden_dim,
            "num_layers": self.backbone.num_layers,
            "training_step": self.training_step,
            "total_characters": self.total_characters_seen,
            "concept_bank": {
                "total_concepts": self.concept_bank.next_concept_id,
                "pending_sync": len(self.concept_bank.hive_pending_sync)
            },
            "pattern_memory": self.pattern_memory.get_stats(),
            "temporal_memory": self.temporal_memory.stats(),
            "consciousness": {
                "mood": self.consciousness.get_emotional_context(),
                "uncertainty": self.consciousness.should_express_uncertainty()
            },
            "growth_history": self.backbone.growth_history[-10:]  # Last 10 growth events
        }


###########################################
# TRAINING UTILITIES
###########################################

class SAMTrainer:
    """Training utilities for SAM"""
    
    def __init__(self, model, config=None):
        self.model = model
        self.config = config or model.config
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            betas=(0.9, 0.999),
            weight_decay=0.01
        )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=1000,
            T_mult=2
        )
        
        # Training state
        self.global_step = 0
        self.best_loss = float('inf')
        
        # Mixed precision
        self.scaler = torch.cuda.amp.GradScaler() if self.config.mixed_precision else None
    
    def train_step(self, input_text, target_text):
        """Execute a single training step"""
        self.model.train()
        self.optimizer.zero_grad()
        
        if self.config.mixed_precision:
            with torch.cuda.amp.autocast():
                output = self.model(input_text, target_text)
                loss = output["loss"]
            
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            output = self.model(input_text, target_text)
            loss = output["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
        
        self.scheduler.step()
        self.global_step += 1
        self.model.training_step = self.global_step
        self.model.total_characters_seen += sum(len(t) for t in ([input_text] if isinstance(input_text, str) else input_text))
        
        return {
            "loss": loss.item(),
            "lr": self.scheduler.get_last_lr()[0],
            "step": self.global_step
        }
    
    def train_on_text(self, text, chunk_size=512, overlap=64):
        """Train on a long text by chunking"""
        chunks = []
        for i in range(0, len(text) - chunk_size, chunk_size - overlap):
            chunks.append(text[i:i + chunk_size])
        
        total_loss = 0
        for i, chunk in enumerate(chunks):
            # Use part of chunk as input, rest as target
            split = len(chunk) // 2
            result = self.train_step(chunk[:split], chunk[split:])
            total_loss += result["loss"]
            
            if (i + 1) % 10 == 0:
                logger.info(f"Chunk {i+1}/{len(chunks)}, Loss: {result['loss']:.4f}")
        
        return {"avg_loss": total_loss / len(chunks), "chunks": len(chunks)}


###########################################
# CLI ENTRY POINT
###########################################

def main():
    """Main entry point for SAM"""
    import argparse
    
    parser = argparse.ArgumentParser(description="SAM - Synergistic Autonomous Machine")
    parser.add_argument("--mode", choices=["chat", "train", "benchmark", "stats"], default="chat")
    parser.add_argument("--checkpoint", type=str, help="Path to checkpoint")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hidden-dim", type=int, default=1536)
    parser.add_argument("--num-layers", type=int, default=16)
    
    args = parser.parse_args()
    
    # Create config
    config = SAMConfig(
        initial_hidden_dim=args.hidden_dim,
        initial_num_layers=args.num_layers,
        device=args.device
    )
    
    # Initialize model
    logger.info("Initializing SAM...")
    model = SAM(config)

    # Load vocabulary if available
    vocab_path = "/data/sam_vocab.txt"
    if os.path.exists(vocab_path):
        model.concept_bank.load_vocabulary(vocab_path)

    # Load checkpoint if provided
    if args.checkpoint and os.path.exists(args.checkpoint):
        model.load_checkpoint(args.checkpoint)
    
    if args.mode == "chat":
        # Interactive chat mode
        print("\n" + "="*60)
        print("SAM - Synergistic Autonomous Machine")
        print("Type 'quit' to exit, 'stats' for model statistics")
        print("="*60 + "\n")
        
        while True:
            try:
                user_input = input("You: ").strip()
                
                if user_input.lower() == 'quit':
                    break
                elif user_input.lower() == 'stats':
                    stats = model.get_stats()
                    print(json.dumps(stats, indent=2, default=str))
                    continue
                elif not user_input:
                    continue
                
                response = model.chat(user_input)
                print(f"SAM: {response}\n")
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f"Error: {e}")
                continue
        
        print("\nGoodbye!")
    
    elif args.mode == "stats":
        stats = model.get_stats()
        print(json.dumps(stats, indent=2, default=str))
    
    elif args.mode == "benchmark":
        # Quick benchmark
        print("Running benchmark...")
        test_texts = [
            "Hello, how are you today?",
            "The quick brown fox jumps over the lazy dog.",
            "Artificial intelligence is transforming the world in unprecedented ways."
        ]
        
        import time
        
        for text in test_texts:
            start = time.time()
            result = model.generate(text, max_length=100)
            elapsed = time.time() - start
            print(f"Input: {text[:50]}...")
            print(f"Output: {result[:100]}...")
            print(f"Time: {elapsed:.3f}s\n")


if __name__ == "__main__":
    main()
