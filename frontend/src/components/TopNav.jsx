import { useState } from 'react'
import { Link, useLocation } from 'react-router-dom'
import { LINKS } from '../config/links.js'
import { useAuth } from '../context/AuthContext.jsx'
import SignInModal from './SignInModal.jsx'

export default function TopNav() {
  const { pathname } = useLocation()
  const { user, signOut } = useAuth()
  const [modalOpen, setModalOpen] = useState(false)

  const isSignedIn = Boolean(user && !user.isAnonymous)
  const label = isSignedIn
    ? user.displayName || user.email || 'Signed in'
    : 'Guest'

  return (
    <>
      <header className="top-nav">
        <div className="top-nav-links">
          <Link to="/" className="top-nav-brand">
            <img
              src="/archive-scout-scroll-horizontal.svg"
              alt=""
              aria-hidden="true"
              width="30"
              height="30"
              className="top-nav-logo"
            />
            <span className="top-nav-brand-text">
              Archive <span className="top-nav-brand-accent">Scout</span>
            </span>
          </Link>
          <nav aria-label="Primary" className="top-nav-links">
            <Link
              to="/"
              className={`top-nav-link ${pathname === '/' ? 'active' : ''}`}
            >
              Chat
            </Link>
            <Link
              to={LINKS.tableRoute}
              className={`top-nav-link ${pathname === LINKS.tableRoute ? 'active' : ''}`}
            >
              Catalog
            </Link>
          </nav>
        </div>

        <div className="auth-slot" data-testid="auth-slot" aria-label="Account status">
          <span>{label}</span>
          {isSignedIn ? (
            <button type="button" className="auth-slot-btn" onClick={() => signOut()}>
              Sign out
            </button>
          ) : (
            <button
              type="button"
              className="auth-slot-btn"
              onClick={() => setModalOpen(true)}
            >
              Sign in
            </button>
          )}
        </div>
      </header>

      <SignInModal 
        isOpen={modalOpen} 
        onClose={() => setModalOpen(false)}
        reason={
          'Sign in with Google or Email/Password to unlock a higher daily usage limit. This is just for reducing the risk of abuse/overuse.'
        }
      />
    </>
  )
}
