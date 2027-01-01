import { useEffect, useState } from 'react'
import { formatAuthError, useAuth } from '../context/AuthContext.jsx'

export default function SignInModal({ isOpen, onClose, reason }) {
  const { signInWithGoogle, signInWithEmail, signUpWithEmail, sendPasswordReset } = useAuth()
  const [mode, setMode] = useState('signin') // 'signin' | 'signup'
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')
  const [resetNotice, setResetNotice] = useState('')

  useEffect(() => {
    if (!isOpen) return undefined
    function handleKeyDown(event) {
      if (event.key === 'Escape') onClose?.()
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [isOpen, onClose])

  useEffect(() => {
    if (isOpen) {
      setError('')
      setResetNotice('')
    }
  }, [isOpen, mode])

  if (!isOpen) return null

  async function handleGoogleSignIn() {
    setError('')
    setResetNotice('')
    setSubmitting(true)
    try {
      await signInWithGoogle()
      onClose?.()
    } catch (err) {
      setError(formatAuthError(err))
    } finally {
      setSubmitting(false)
    }
  }

  async function handleEmailSubmit(event) {
    event.preventDefault()
    setError('')
    setResetNotice('')
    setSubmitting(true)
    try {
      if (mode === 'signup') {
        await signUpWithEmail(email, password)
      } else {
        await signInWithEmail(email, password)
      }
      onClose?.()
    } catch (err) {
      setError(formatAuthError(err))
    } finally {
      setSubmitting(false)
    }
  }

  async function handleForgotPassword() {
    setError('')
    setResetNotice('')
    if (!email.trim()) {
      setError('Please enter your email address first.')
      return
    }
    setSubmitting(true)
    try {
      const message = await sendPasswordReset(email)
      setResetNotice(message)
    } catch (err) {
      setError(formatAuthError(err))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose?.()
      }}
    >
      <div
        className="modal-card"
        role="dialog"
        aria-modal="true"
        aria-labelledby="signin-modal-title"
      >
        <div className="modal-header">
          <h2 id="signin-modal-title">
            {mode === 'signup' ? 'Create an account' : 'Sign in'}
          </h2>
          <button
            type="button"
            className="modal-close"
            aria-label="Close sign-in dialog"
            onClick={onClose}
          >
            ×
          </button>
        </div>

        <p className="modal-subtitle">
          {reason || 'Sign in to get a higher daily message limit and keep your account linked.'}
        </p>

        <button
          type="button"
          className="btn modal-google-btn"
          onClick={handleGoogleSignIn}
          disabled={submitting}
        >
          Continue with Google
        </button>

        <div className="modal-divider" aria-hidden="true">
          <span>or</span>
        </div>

        <form onSubmit={handleEmailSubmit} className="modal-form">
          <div className="control-group">
            <label htmlFor="auth-email">Email</label>
            <input
              id="auth-email"
              type="email"
              className="input"
              value={email}
              onChange={(event) => setEmail(event.target.value)}
              autoComplete="email"
              required
            />
          </div>

          <div className="control-group">
            <label htmlFor="auth-password">Password</label>
            <input
              id="auth-password"
              type="password"
              className="input"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              autoComplete={mode === 'signup' ? 'new-password' : 'current-password'}
              required
            />
          </div>

          {error && (
            <p className="modal-error" role="alert">
              {error}
            </p>
          )}
          {resetNotice && (
            <p className="modal-notice" role="status">
              {resetNotice}
            </p>
          )}

          <button type="submit" className="btn btn-primary" disabled={submitting}>
            {mode === 'signup' ? 'Create account with Email' : 'Sign in with Email'}
          </button>
        </form>

        <div className="modal-footer-actions">
          <button
            type="button"
            className="link-btn"
            onClick={handleForgotPassword}
            disabled={submitting}
          >
            Forgot password?
          </button>
          <button
            type="button"
            className="link-btn"
            onClick={() => setMode((prev) => (prev === 'signin' ? 'signup' : 'signin'))}
            disabled={submitting}
          >
            {mode === 'signup' ? 'Already have an account? Sign in' : 'Need an account? Sign up'}
          </button>
        </div>
      </div>
    </div>
  )
}
