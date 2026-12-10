import { describe, it, expect, vi, afterEach } from 'vitest'
import { sendMessageStream } from './api'

const callbacks = () => ({
  onToken: vi.fn(),
  onSources: vi.fn(),
  onError: vi.fn(),
  onDone: vi.fn(),
})

describe('sendMessageStream', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('passes a user message for rate limiting', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('slow down', { status: 429 })))
    const cb = callbacks()
    await sendMessageStream({ message: 'Hi' }, cb)
    expect(cb.onError).toHaveBeenCalledWith('slow down', expect.stringMatching(/Trop de messages/))
    expect(cb.onDone).toHaveBeenCalled()
  })

  it('passes no user message for other errors', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('boom', { status: 500 })))
    const cb = callbacks()
    await sendMessageStream({ message: 'Hi' }, cb)
    expect(cb.onError).toHaveBeenCalledWith('boom', undefined)
  })
})
