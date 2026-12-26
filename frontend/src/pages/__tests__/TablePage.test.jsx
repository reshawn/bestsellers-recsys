import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import TopNav from '../../components/TopNav.jsx'
import TablePage from '../TablePage.jsx'

const SAMPLE_BOOKS = {
  items: [
    {
      hpl_index: 1,
      title: 'Dune',
      first_author: 'Frank Herbert',
      category: 'Fiction',
      cat8_single: 'Sci-Fi',
      perceived_pace: 'Moderate',
      plot_pace: 'Fast',
      valence: 0.42,
      arousal: 0.78,
      mood_weights: { adventurous: 0.9, tense: 0.7 },
    },
    {
      hpl_index: 2,
      title: 'Atomic Habits',
      first_author: 'James Clear',
      category: 'Nonfiction',
      cat8_single: 'Self-Help',
      perceived_pace: 'Fast',
      plot_pace: 'Moderate',
      valence: 0.81,
      arousal: 0.55,
      mood_weights: { hopeful: 0.85 },
    },
  ],
  total: 42,
  page: 1,
  page_size: 25,
}

const SAMPLE_DETAIL = {
  hpl_index: 1,
  title: 'Dune',
  first_author: 'Frank Herbert',
  category: 'Fiction',
  cat8_single: 'Sci-Fi',
  perceived_pace: 'Moderate',
  plot_pace: 'Fast',
  valence: 0.42,
  arousal: 0.78,
  mood_weights: { adventurous: 0.9, tense: 0.7 },
  description: 'A desert planet saga about politics, prophecy, and survival.',
  subject_list: ['Space opera', 'Desert planets'],
  first_publish_year: 1965,
}

function renderTableRoute() {
  return render(
    <MemoryRouter initialEntries={['/table']}>
      <TopNav />
      <Routes>
        <Route path="/table" element={<TablePage />} />
      </Routes>
    </MemoryRouter>,
  )
}

function getBooksCalls(fetchMock) {
  return fetchMock.mock.calls
    .map(([url]) => String(url))
    .filter((url) => url.startsWith('/api/books?'))
}

describe('TablePage', () => {
  beforeEach(() => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url) => {
        const target = String(url)
        if (target === '/api/moods') {
          return { ok: true, json: async () => ({ moods: ['adventurous', 'hopeful', 'tense'] }) }
        }
        if (target === '/api/books/1') {
          return { ok: true, json: async () => SAMPLE_DETAIL }
        }
        if (target.startsWith('/api/books?')) {
          return { ok: true, json: async () => SAMPLE_BOOKS }
        }
        return { ok: false, status: 404, json: async () => ({ detail: 'Not found' }) }
      }),
    )
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('renders /table without sign-in and displays paginated rows', async () => {
    renderTableRoute()

    expect(screen.getByRole('heading', { name: /bestsellers catalog/i })).toBeInTheDocument()
    expect(screen.getByTestId('auth-slot')).toBeInTheDocument()

    expect(await screen.findByText('Dune')).toBeInTheDocument()
    expect(screen.getByText('Atomic Habits')).toBeInTheDocument()
    expect(screen.getByTestId('catalog-total')).toHaveTextContent('42 books')
    expect(screen.getByText('Page 1 of 2')).toBeInTheDocument()
  })

  it('sends expected query params on debounced search, filter, and sort changes', async () => {
    const user = userEvent.setup()
    renderTableRoute()
    await screen.findByText('Dune')

    // Debounced search
    await user.type(screen.getByRole('searchbox', { name: /search/i }), 'dune')
    await waitFor(() => {
      const urls = getBooksCalls(fetch)
      expect(urls.some((u) => new URL(u, 'http://localhost').searchParams.get('q') === 'dune')).toBe(
        true,
      )
    })

    // Category filter
    await user.selectOptions(screen.getByLabelText(/category/i), 'Fiction')
    await waitFor(() => {
      const urls = getBooksCalls(fetch)
      expect(
        urls.some((u) => new URL(u, 'http://localhost').searchParams.get('category') === 'Fiction'),
      ).toBe(true)
    })

    // Mood filter (loaded from /api/moods)
    await user.selectOptions(screen.getByLabelText(/mood/i), 'adventurous')
    await waitFor(() => {
      const urls = getBooksCalls(fetch)
      expect(
        urls.some((u) => new URL(u, 'http://localhost').searchParams.get('mood') === 'adventurous'),
      ).toBe(true)
    })

    // Column sort toggle
    await user.click(screen.getByRole('button', { name: /valence/i }))
    await waitFor(() => {
      const urls = getBooksCalls(fetch)
      expect(
        urls.some((u) => {
          const sp = new URL(u, 'http://localhost').searchParams
          return sp.get('sort_by') === 'valence' && sp.get('sort_dir') === 'desc'
        }),
      ).toBe(true)
    })
  })

  it('lazily fetches /api/books/{id} and renders BookDetailCard when a row is clicked', async () => {
    const user = userEvent.setup()
    renderTableRoute()

    const titleCell = await screen.findByText('Dune')
    expect(fetch).not.toHaveBeenCalledWith('/api/books/1')

    await user.click(titleCell)

    const detailCard = await screen.findByTestId('book-detail-card')
    expect(detailCard).toBeInTheDocument()
    expect(fetch).toHaveBeenCalledWith('/api/books/1')
    expect(
      screen.getByText(/desert planet saga about politics, prophecy, and survival/i),
    ).toBeInTheDocument()
    expect(screen.getByText('Space opera, Desert planets')).toBeInTheDocument()
    expect(screen.getByText('1965')).toBeInTheDocument()
  })
})
