import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { links } from '../../config/links.js'

const authMocks = vi.hoisted(() => {
  const mockAuth = { currentUser: null }
  const mockGoogleCredentialFromResult = vi.fn(() => ({ providerId: 'google.com' }))
  const mockEmailCredential = vi.fn((email, password) => ({
    providerId: 'password',
    email,
    password,
  }))

  class MockGoogleAuthProvider {
    static credentialFromResult = mockGoogleCredentialFromResult
  }

  class MockEmailAuthProvider {
    static credential = mockEmailCredential
  }

  return {
    mockAuth,
    mockGoogleCredentialFromResult,
    mockEmailCredential,
    MockGoogleAuthProvider,
    MockEmailAuthProvider,
    onAuthStateChanged: vi.fn(),
    signInAnonymously: vi.fn(),
    linkWithCredential: vi.fn(),
    linkWithPopup: vi.fn(),
    signInWithPopup: vi.fn(),
    signInWithEmailAndPassword: vi.fn(),
    createUserWithEmailAndPassword: vi.fn(),
    sendPasswordResetEmail: vi.fn(),
    signOut: vi.fn(),
  }
})

vi.mock('firebase/auth', () => ({
  getAuth: vi.fn(() => authMocks.mockAuth),
  GoogleAuthProvider: authMocks.MockGoogleAuthProvider,
  EmailAuthProvider: authMocks.MockEmailAuthProvider,
  onAuthStateChanged: authMocks.onAuthStateChanged,
  signInAnonymously: authMocks.signInAnonymously,
  linkWithCredential: authMocks.linkWithCredential,
  linkWithPopup: authMocks.linkWithPopup,
  signInWithPopup: authMocks.signInWithPopup,
  signInWithEmailAndPassword: authMocks.signInWithEmailAndPassword,
  createUserWithEmailAndPassword: authMocks.createUserWithEmailAndPassword,
  sendPasswordResetEmail: authMocks.sendPasswordResetEmail,
  signOut: authMocks.signOut,
}))

vi.mock('../../firebase.js', () => ({
  firebaseApp: {},
  auth: authMocks.mockAuth,
}))

import TopNav from '../../components/TopNav.jsx'
import { AuthProvider } from '../../context/AuthContext.jsx'
import ChatPage from '../ChatPage.jsx'

function makeUser({ uid = 'anon-1', isAnonymous = true, token = 'anon-token', email = null } = {}) {
  return {
    uid,
    isAnonymous,
    email,
    displayName: email ? email.split('@')[0] : null,
    getIdToken: vi.fn(async () => token),
  }
}

function renderChatRoute() {
  return render(
    <AuthProvider>
      <MemoryRouter initialEntries={['/']}>
        <TopNav />
        <Routes>
          <Route path="/" element={<ChatPage />} />
          <Route path={links.tableRoute} element={<div>Catalog Table Route</div>} />
        </Routes>
      </MemoryRouter>
    </AuthProvider>,
  )
}

describe('ChatPage and AuthContext', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    const anonUser = makeUser()
    authMocks.mockAuth.currentUser = anonUser
    authMocks.onAuthStateChanged.mockImplementation((_auth, cb) => {
      cb(anonUser)
      return () => {}
    })
    authMocks.signInAnonymously.mockResolvedValue({ user: anonUser })
    vi.stubGlobal('fetch', vi.fn())
  })

  it('renders the welcome block with /table, coffee, paper, and Notion links and fetches no history', () => {
    renderChatRoute()

    const tableLink = screen.getByRole('link', { name: 'Explore the 15k Catalog Table' })
    expect(tableLink).toHaveAttribute('href', links.tableRoute)

    const coffeeLink = screen.getByRole('link', {
      name: 'Please consider buying me a cup of coffee if you like this app',
    })
    expect(coffeeLink).toHaveAttribute('href', links.coffeeUrl)

    const paperLink = screen.getByRole('link', { name: /Related Article/i })
    expect(paperLink).toHaveAttribute('href', links.paperUrl)

    const notionLink = screen.getByRole('link', { name: /Prompt examples, feedback form, and more/i })
    expect(notionLink).toHaveAttribute('href', links.notionPromptsUrl)

    expect(global.fetch).not.toHaveBeenCalled()
  })

  it('attaches Bearer token on POST /api/chat and renders reply, quota, and expandable book cards', async () => {
    const user = userEvent.setup()
    global.fetch.mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => ({
        reply: 'Here are two fast-paced sci-fi picks from the catalog.',
        book_cards: [
          {
            hpl_index: 101,
            title: 'Project Hail Mary',
            first_author: 'Andy Weir',
            category: 'Fiction',
            cat8_single: 'Sci-Fi',
            perceived_pace: 'Fast',
            plot_pace: 'Fast',
            valence: 0.72,
            arousal: 0.81,
            year: 2021,
          },
        ],
        quota: { date: '2026-12-26', used: 1, limit: 5, remaining: 4 },
      }),
    })

    renderChatRoute()

    await user.type(screen.getByRole('textbox', { name: 'Message' }), 'Fast sci-fi books')
    await user.click(screen.getByRole('button', { name: 'Send' }))

    await waitFor(() => {
      expect(global.fetch).toHaveBeenCalledWith(
        '/api/chat',
        expect.objectContaining({
          method: 'POST',
          headers: expect.objectContaining({
            'Content-Type': 'application/json',
            Authorization: 'Bearer anon-token',
          }),
        }),
      )
    })

    expect(
      await screen.findByText('Here are two fast-paced sci-fi picks from the catalog.'),
    ).toBeInTheDocument()
    expect(screen.getByTestId('quota-counter')).toHaveTextContent(
      '4 of 5 daily messages remaining',
    )

    const cardToggle = screen.getByRole('button', { name: /Project Hail Mary/i })
    expect(cardToggle).toHaveAttribute('aria-expanded', 'false')
    await user.click(cardToggle)
    expect(cardToggle).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByText('Perceived pace')).toBeInTheDocument()
    expect(screen.getByText('0.72')).toBeInTheDocument()
  })

  it('shows sign-in modal trigger on HTTP 429 with Google and Email/Password options', async () => {
    const user = userEvent.setup()
    global.fetch.mockResolvedValueOnce({
      ok: false,
      status: 429,
      json: async () => ({
        detail: 'Daily chat limit reached (5/day). Sign in for a higher limit.',
      }),
    })

    renderChatRoute()

    await user.type(screen.getByRole('textbox', { name: 'Message' }), 'Another recommendation')
    await user.click(screen.getByRole('button', { name: 'Send' }))

    expect(
      await screen.findByText('Daily chat limit reached (5/day). Sign in for a higher limit.'),
    ).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Sign in for a higher limit' }))

    expect(screen.getByRole('dialog')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Continue with Google' })).toBeInTheDocument()
    expect(screen.getByLabelText('Email')).toBeInTheDocument()
    expect(screen.getByLabelText('Password')).toBeInTheDocument()
  })

  it('falls back to signInWithPopup when Google linkWithPopup throws credential-already-in-use', async () => {
    const user = userEvent.setup()
    const googleUser = makeUser({ uid: 'g-1', isAnonymous: false, email: 'reader@example.com' })
    authMocks.linkWithPopup.mockRejectedValueOnce({ code: 'auth/credential-already-in-use' })
    authMocks.signInWithPopup.mockResolvedValueOnce({ user: googleUser })

    renderChatRoute()

    await user.click(screen.getByRole('button', { name: 'Sign in (Google or Email)' }))
    await user.click(screen.getByRole('button', { name: 'Continue with Google' }))

    await waitFor(() => {
      expect(authMocks.linkWithPopup).toHaveBeenCalledTimes(1)
      expect(authMocks.signInWithPopup).toHaveBeenCalledTimes(1)
    })
  })

  it('falls back to signInWithEmailAndPassword when Email sign-up throws credential-already-in-use', async () => {
    const user = userEvent.setup()
    const emailUser = makeUser({ uid: 'e-1', isAnonymous: false, email: 'reader@example.com' })
    authMocks.linkWithCredential.mockRejectedValueOnce({ code: 'auth/credential-already-in-use' })
    authMocks.signInWithEmailAndPassword.mockResolvedValueOnce({ user: emailUser })

    renderChatRoute()

    await user.click(screen.getByRole('button', { name: 'Sign in (Google or Email)' }))
    await user.click(screen.getByRole('button', { name: /Need an account\? Sign up/i }))
    await user.type(screen.getByLabelText('Email'), 'reader@example.com')
    await user.type(screen.getByLabelText('Password'), 'secret123')
    await user.click(screen.getByRole('button', { name: 'Create account with Email' }))

    await waitFor(() => {
      expect(authMocks.mockEmailCredential).toHaveBeenCalledWith('reader@example.com', 'secret123')
      expect(authMocks.linkWithCredential).toHaveBeenCalledTimes(1)
      expect(authMocks.signInWithEmailAndPassword).toHaveBeenCalledWith(
        authMocks.mockAuth,
        'reader@example.com',
        'secret123',
      )
    })
  })

  it('shows generic password reset confirmation and handles auth/too-many-requests', async () => {
    const user = userEvent.setup()
    authMocks.sendPasswordResetEmail
      .mockResolvedValueOnce(undefined)
      .mockRejectedValueOnce({ code: 'auth/too-many-requests' })

    renderChatRoute()

    await user.click(screen.getByRole('button', { name: 'Sign in (Google or Email)' }))
    await user.type(screen.getByLabelText('Email'), 'reader@example.com')
    await user.click(screen.getByRole('button', { name: 'Forgot password?' }))

    expect(
      await screen.findByText(
        'If an account exists for that email, a password reset link has been sent.',
      ),
    ).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Forgot password?' }))

    expect(
      await screen.findByText('Too many attempts. Please wait a moment and try again.'),
    ).toBeInTheDocument()
  })

  it('sends the same session_id across consecutive chat turns', async () => {
    const user = userEvent.setup()
    global.fetch
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ reply: 'First reply.', book_cards: [] }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({ reply: 'Second reply.', book_cards: [] }),
      })

    renderChatRoute()

    await user.type(screen.getByRole('textbox', { name: 'Message' }), 'Turn one')
    await user.click(screen.getByRole('button', { name: 'Send' }))
    await screen.findByText('First reply.')

    await user.type(screen.getByRole('textbox', { name: 'Message' }), 'Turn two')
    await user.click(screen.getByRole('button', { name: 'Send' }))
    await screen.findByText('Second reply.')

    const firstBody = JSON.parse(global.fetch.mock.calls[0][1].body)
    const secondBody = JSON.parse(global.fetch.mock.calls[1][1].body)

    expect(typeof firstBody.session_id).toBe('string')
    expect(firstBody.session_id.length).toBeGreaterThanOrEqual(8)
    expect(secondBody.session_id).toBe(firstBody.session_id)
  })


})
