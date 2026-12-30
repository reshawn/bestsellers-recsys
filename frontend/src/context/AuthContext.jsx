import { createContext, useCallback, useContext, useEffect, useMemo, useState, useRef } from 'react'
import {
  EmailAuthProvider,
  GoogleAuthProvider,
  createUserWithEmailAndPassword,
  linkWithCredential,
  linkWithPopup,
  onAuthStateChanged,
  sendPasswordResetEmail,
  signInAnonymously,
  signInWithEmailAndPassword,
  signInWithPopup,
  signOut as firebaseSignOut,
} from 'firebase/auth'
import { auth } from '../firebase.js'

const CREDENTIAL_IN_USE_CODES = new Set([
  'auth/credential-already-in-use',
  'credential-already-in-use',
  'auth/email-already-in-use',
  'email-already-in-use',
])

const GOOGLE_IN_USE_CODES = new Set([
  'auth/credential-already-in-use',
  'credential-already-in-use',
])

export function formatAuthError(error) {
  const code = error?.code || ''
  if (code === 'auth/invalid-email') {
    return 'Please enter a valid email address.'
  }
  if (code === 'auth/too-many-requests') {
    return 'Too many attempts. Please wait a moment and try again.'
  }
  if (code === 'auth/weak-password') {
    return 'Password should be at least 6 characters.'
  }
  if (
    code === 'auth/invalid-credential' ||
    code === 'auth/wrong-password' ||
    code === 'auth/user-not-found'
  ) {
    return 'Invalid email or password.'
  }
  if (code === 'auth/popup-closed-by-user') {
    return 'Sign-in popup was closed before completing.'
  }
  return error?.message || 'Authentication failed. Please try again.'
}

const DEFAULT_AUTH_CONTEXT = {
  user: null,
  loading: false,
  ensureSignedIn: async () => null,
  getIdToken: async () => null,
  signInWithGoogle: async () => null,
  signInWithEmail: async () => null,
  signUpWithEmail: async () => null,
  sendPasswordReset: async () => '',
  signOut: async () => {},
}

const AuthContext = createContext(DEFAULT_AUTH_CONTEXT)

export function AuthProvider({ children }) {
  const [user, setUser] = useState(auth?.currentUser ?? null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const unsubscribe = onAuthStateChanged(auth, (nextUser) => {
      setUser(nextUser)
      setLoading(false)
    })
    return unsubscribe
  }, [])

  const pendingSignInRef = useRef(null)

  const ensureSignedIn = useCallback(async () => {
    if (typeof auth.authStateReady === 'function') {
      await auth.authStateReady()
    }
    if (auth.currentUser) return auth.currentUser
    if (!pendingSignInRef.current) {
      pendingSignInRef.current = signInAnonymously(auth)
        .then((res) => {
          setUser(res.user)
          return res.user
        })
        .finally(() => {
          pendingSignInRef.current = null
        })
    }
    return pendingSignInRef.current
  }, [])

  const getIdToken = useCallback(async () => {
    const activeUser = await ensureSignedIn()
    if (!activeUser || typeof activeUser.getIdToken !== 'function') {
      return null
    }
    return activeUser.getIdToken()
  }, [ensureSignedIn])

  const signInWithGoogle = useCallback(async () => {
    const provider = new GoogleAuthProvider();
    const activeUser = auth.currentUser || user;

    if (activeUser?.isAnonymous) {
      try {
        const result = await linkWithPopup(activeUser, provider);
        setUser(result.user);
        return result.user;
      } catch (err) {
        if (GOOGLE_IN_USE_CODES.has(err?.code)) {
          const result = await signInWithPopup(auth, provider);
          setUser(result.user);
          return result.user;
        }
        throw err;
      }
    }

    const result = await signInWithPopup(auth, provider);
    setUser(result.user);
    return result.user;
  }, [user]);

  const signInWithEmail = useCallback(async (email, password) => {
    const result = await signInWithEmailAndPassword(auth, email.trim(), password)
    setUser(result.user)
    return result.user
  }, [])

  const signUpWithEmail = useCallback(
    async (email, password) => {
      const normalizedEmail = email.trim()
      const activeUser = auth.currentUser || user

      if (activeUser?.isAnonymous) {
        const credential = EmailAuthProvider.credential(normalizedEmail, password)
        try {
          const result = await linkWithCredential(activeUser, credential)
          setUser(result.user)
          return result.user
        } catch (err) {
          if (CREDENTIAL_IN_USE_CODES.has(err?.code)) {
            const result = await signInWithEmailAndPassword(auth, normalizedEmail, password)
            setUser(result.user)
            return result.user
          }
          throw err
        }
      }

      try {
        const result = await createUserWithEmailAndPassword(auth, normalizedEmail, password)
        setUser(result.user)
        return result.user
      } catch (err) {
        if (CREDENTIAL_IN_USE_CODES.has(err?.code)) {
          const result = await signInWithEmailAndPassword(auth, normalizedEmail, password)
          setUser(result.user)
          return result.user
        }
        throw err
      }
    },
    [user],
  )

  const sendPasswordReset = useCallback(async (email) => {
    await sendPasswordResetEmail(auth, email.trim())
    return 'If an account exists for that email, a password reset link has been sent.'
  }, [])

  const signOut = useCallback(async () => {
    await firebaseSignOut(auth)
    setUser(null)
  }, [])

  const value = useMemo(
    () => ({
      user,
      loading,
      ensureSignedIn,
      getIdToken,
      signInWithGoogle,
      signInWithEmail,
      signUpWithEmail,
      sendPasswordReset,
      signOut,
    }),
    [
      user,
      loading,
      ensureSignedIn,
      getIdToken,
      signInWithGoogle,
      signInWithEmail,
      signUpWithEmail,
      sendPasswordReset,
      signOut,
    ],
  )

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}

export function useAuth() {
  return useContext(AuthContext)
}
