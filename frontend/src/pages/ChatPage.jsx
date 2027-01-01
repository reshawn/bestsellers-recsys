import { useEffect, useRef, useState } from 'react'
import { Link, useLocation } from 'react-router-dom'
import ChatBookCard from '../components/ChatBookCard.jsx'
import SignInModal from '../components/SignInModal.jsx'
import { links } from '../config/links.js'
import { API_BASE_URL } from '../config/api.js'
import { useAuth } from '../context/AuthContext.jsx'
import ReactMarkdown from 'react-markdown'

export default function ChatPage() {
  const { user, ensureSignedIn, getIdToken } = useAuth()
  let welcome_msg = "Welcome to Archive Scout. Guest sessions include 5 messages per day; sign in for a higher daily limit (as a safeguard against expensive overuse). Because this is an early version, leaving or refreshing this page clears the chat, so please save anything you want to keep. Lastly, see the card above for the catalog table, prompt suggestions, and project links."
  const [messages, setMessages] = useState([{'id':'assistant-0','role':'assistant', 'content':welcome_msg, 'bookCards':[]}])
  const [input, setInput] = useState('')
  const [sending, setSending] = useState(false)
  const [error, setError] = useState('')
  const [quota, setQuota] = useState(null)
  const [quotaPrompt, setQuotaPrompt] = useState('')
  const [signInOpen, setSignInOpen] = useState(false)
  const [sessionId] = useState(() => crypto.randomUUID())
  const streamEndRef = useRef(null)

  // Silently ensure an anonymous session on `/` so first chat send is fast.
  // Never fetches prior Firestore chat history in v1.
  useEffect(() => {
    let active = true
    ensureSignedIn().catch(() => {
      if (active) {
        // Retry lazily when the user sends a message.
      }
    })
    return () => {
      active = false
    }
  }, [ensureSignedIn])

  useEffect(() => { // >1 to avoid scroll when on first load. useEffect runs on mount and change
    if (messages.length > 1 || sending) { 
      streamEndRef.current?.scrollIntoView?.({ behavior: 'smooth' })
    }
  }, [messages, sending])

  // Repeat the scroll to bottom after switching back into view
  const { pathname } = useLocation()
  useEffect(() => {
    if (pathname === '/' && (messages.length > 1 || sending)) {
      streamEndRef.current?.scrollIntoView?.({ behavior: 'smooth' })
    }
  }, [messages, sending, pathname])

  async function handleSubmit(event) {
    event.preventDefault()
    const trimmed = input.trim()
    if (!trimmed || sending) return

    const userMessage = {
      id: `user-${Date.now()}`,
      role: 'user',
      content: trimmed,
    }
    const nextMessages = [...messages, userMessage]
    setMessages(nextMessages)
    setInput('')
    setError('')
    setQuotaPrompt('')
    setSending(true)

    try {
      const token = await getIdToken()
      const headers = { 'Content-Type': 'application/json' }
      if (token) {
        headers.Authorization = `Bearer ${token}`
      }

      const response = await fetch(`${API_BASE_URL}/api/chat`, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          session_id: sessionId,
          messages: nextMessages.map(({ role, content }) => ({ role, content })),
        }),
      })

      if (response.status === 429) {
        let detail = 'Daily message limit reached. Sign in to continue chatting.'
        try {
          const payload = await response.json()
          if (payload?.detail) detail = payload.detail
        } catch {
          // Keep default friendly message.
        }
        setQuotaPrompt(detail)
        return
      }

      if (!response.ok) {
        let detail = `Request failed (${response.status})`
        try {
          const payload = await response.json()
          if (payload?.detail) detail = payload.detail
        } catch {
          // Keep fallback status error.
        }
        throw new Error(detail)
      }

      const data = await response.json()
      if (data.quota) {
        setQuota(data.quota)
      }
      setMessages((prev) => [
        ...prev,
        {
          id: `assistant-${Date.now()}`,
          role: 'assistant',
          content: data.reply || '',
          bookCards: Array.isArray(data.book_cards) ? data.book_cards : [],
        },
      ])
    } catch (err) {
      setError(err?.message || 'Unable to send message. Please try again.')
    } finally {
      setSending(false)
    }
  }

  return (
    <main className="chat-page">
      <div className="chat-stream" role="log" aria-live="polite" aria-label="Conversation">
        <section className="chat-welcome-bubble" aria-labelledby="chat-welcome-heading">
          <h1 id="chat-welcome-heading">Archive Scout — NYT Bestsellers Recommender</h1>
          <p className="chat-welcome-desc">
            Ask for books by mood, pacing, themes, or titles you already loved. Recommendations
            are grounded in our NYT bestsellers catalog with hybrid search and sequential
            matching.
          </p>

          <div className="chat-welcome-actions">
            <Link to={links.tableRoute} className="btn btn-primary">
              Explore the 14K Catalog
            </Link>
            <a
              href={links.coffeeUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="btn chat-coffee-btn"
            >
              Please consider buying me a cup of coffee if you like this app
            </a>
          </div>

          <div className="chat-welcome-links">
            <a href={links.paperUrl} target="_blank" rel="noopener noreferrer">
              Related Article
            </a>
            <span aria-hidden="true">·</span>
            <a href={links.notionPromptsUrl} target="_blank" rel="noopener noreferrer">
              Prompt examples, feedback form, and more
            </a>
          </div>
        </section>

        {messages.map((msg) => (
          <div
            key={msg.id}
            className={`chat-bubble ${msg.role === 'user' ? 'chat-bubble-user' : 'chat-bubble-assistant'}`}
          >
            {msg.role === 'assistant' ? (
              <div className="chat-bubble-text chat-bubble-markdown">
                <ReactMarkdown
                  components={{
                    a: ({ href, children }) => (
                      <a href={href} target="_blank" rel="noopener noreferrer">
                        {children}
                      </a>
                    ),
                  }}
                >
                  {msg.content}
                </ReactMarkdown>
              </div>
            ) : (
              <p className="chat-bubble-text">{msg.content}</p>
            )}
            {msg.bookCards && msg.bookCards.length > 0 && (
              <div className="chat-book-list" aria-label="Recommended books">
                {msg.bookCards.map((book, idx) => (
                  <ChatBookCard key={book.hpl_index ?? `${book.title}-${idx}`} book={book} />
                ))}
              </div>
            )}
          </div>
        ))}

        {sending && (
          <div className="chat-bubble chat-bubble-assistant chat-loading" role="status">
            Searching the catalog…
          </div>
        )}

        {quotaPrompt && (
          <div className="chat-quota-banner" role="alert">
            <p>{quotaPrompt}</p>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => setSignInOpen(true)}
            >
              Sign in for a higher limit
            </button>
          </div>
        )}

        {error && (
          <div className="chat-error-banner" role="alert">
            {error}
          </div>
        )}

        <div ref={streamEndRef} />
      </div>

      <form className="chat-composer" onSubmit={handleSubmit}>
        <div className="chat-composer-inner">
          <input
            type="text"
            className="input chat-input"
            aria-label="Message"
            placeholder="Describe a mood, pace, genre, or a book you loved…"
            value={input}
            onChange={(event) => setInput(event.target.value)}
            disabled={sending}
          />
          <button
            type="submit"
            className="btn btn-primary"
            disabled={sending || !input.trim()}
          >
            Send
          </button>
        </div>

        <div className="chat-status-row">
          <span className="chat-quota-counter" data-testid="quota-counter">
            {quota
              ? `${quota.remaining} of ${quota.limit} daily messages remaining`
              : user && !user.isAnonymous
                ? 'Signed in'
                : 'Guest session — daily limit applies'}
          </span>
          {(!user || user.isAnonymous) && (
            <button
              type="button"
              className="link-btn"
              onClick={() => setSignInOpen(true)}
            >
              Sign in for a higher daily quota
            </button>
          )}
        </div>
      </form>

      <SignInModal
        isOpen={signInOpen}
        onClose={() => setSignInOpen(false)}
        reason={
          quotaPrompt ||
          'Sign in with Google or Email/Password to unlock a higher daily usage limit. This is just for reducing the risk of abuse/overuse.'
        }
      />
    </main>
  )
}
