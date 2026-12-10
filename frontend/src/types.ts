// ChatRequest is generated from backend/openapi.json (`npm run openapi`); the rest isn't in the schema.
import type { components } from './api-types';

export interface Source {
  filename: string;
  page: number;
  highlights: string[];
}

export interface Message {
  role: 'user' | 'assistant';
  content: string;
  sources?: Source[];
  timestamp: Date;
}

export type ChatRequest = components['schemas']['ChatRequest'];
