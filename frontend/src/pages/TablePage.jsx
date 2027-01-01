import { Fragment, useEffect, useMemo, useRef, useState } from 'react'
import {
  flexRender,
  rowExpandingFeature,
  rowPaginationFeature,
  rowSortingFeature,
  tableFeatures,
  useTable,
} from '@tanstack/react-table'
import BookDetailCard from '../components/BookDetailCard.jsx'
import { API_BASE_URL } from '../config/api.js'

const features = tableFeatures({
  rowSortingFeature,
  rowPaginationFeature,
  rowExpandingFeature,
})

const PAGE_SIZE = 25
const DEBOUNCE_MS = 300
const DEFAULT_SORT = [{ id: 'first_list_appearance', desc: true }]

// const CATEGORY_OPTIONS = ['Fiction', 'Non-Fiction']
const CATEGORY_OPTIONS = [    "Fantasy",
    "Sci-Fi",
    "Mystery",
    "Thriller",
    "Romance",
    "Historical",
    "Horror",
    "Contemporary/General",
    "History & Biography",
    "Society, Politics, & Law",
    "Economics, Business, & Finance",
    "Science, Mathematics, & Technology",
    "Medicine, Health, & Psychology",
    "Philosophy, Religion, & Mythology",
    "Arts, Literature, & Media",
    "Practical Arts, Recreation, & Reference"
  ]
const PACE_OPTIONS = ['Slow', 'Medium', 'Fast']

function formatNumber(value) {
  if (typeof value !== 'number' || Number.isNaN(value)) return '—'
  return value.toFixed(2)
}

function topMoods(moodWeights) {
  if (!moodWeights || typeof moodWeights !== 'object') return []
  return Object.entries(moodWeights)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 2)
    .map(([mood]) => mood)
}

export default function TablePage() {
  const [searchInput, setSearchInput] = useState('')
  const [debouncedQuery, setDebouncedQuery] = useState('')
  const [category, setCategory] = useState('')
  const [selectedMoods, setSelectedMoods] = useState([])
  const [moodTrayOpen, setMoodTrayOpen] = useState(false)
  const [perceivedPace, setPerceivedPace] = useState('')
  const [plotPace, setPlotPace] = useState('')
  const [availableMoods, setAvailableMoods] = useState([])

  const [pagination, setPagination] = useState({ pageIndex: 0, pageSize: PAGE_SIZE })
  const [sorting, setSorting] = useState(DEFAULT_SORT)
  const [expanded, setExpanded] = useState({})

  const [rows, setRows] = useState([])
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const [detailCache, setDetailCache] = useState({})
  const [detailLoading, setDetailLoading] = useState({})
  const [detailError, setDetailError] = useState({})

  const prevQueryRef = useRef('')

  // Debounce keyword search input before hitting GET /api/books
  useEffect(() => {
    const timer = setTimeout(() => {
      const nextQuery = searchInput.trim()
      if (nextQuery === prevQueryRef.current) return

      const hadQuery = Boolean(prevQueryRef.current)
      const hasQuery = Boolean(nextQuery)
      prevQueryRef.current = nextQuery

      setDebouncedQuery(nextQuery)
      setPagination((prev) => (prev.pageIndex === 0 ? prev : { ...prev, pageIndex: 0 }))

      if (hasQuery) {
        // Any new or edited search query switches sorting to relevance.
        setSorting((prev) => (prev.length === 0 ? prev : []))
      } else if (hadQuery) {
        // Leaving search mode: restore default Newest sort from relevance mode.
        setSorting((prev) => (prev.length === 0 ? DEFAULT_SORT : prev))
      }
    }, DEBOUNCE_MS)
    return () => clearTimeout(timer)
  }, [searchInput])

  // Load distinct mood options for filter dropdown
  useEffect(() => {
    let active = true
    fetch(`${API_BASE_URL}/api/moods`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (active && data && Array.isArray(data.moods)) {
          setAvailableMoods(data.moods)
        }
      })
      .catch(() => {
        // Non-fatal: filter dropdown can still operate cleanly if /api/moods is unavailable
      })
    return () => {
      active = false
    }
  }, [])

  // Fetch paginated catalog rows from GET /api/books
  useEffect(() => {
    const controller = new AbortController()
    const params = new URLSearchParams()
    params.set('page', String(pagination.pageIndex + 1))
    params.set('page_size', String(pagination.pageSize))

    const activeSort = sorting[0]
    if (activeSort) {
      params.set('sort_by', activeSort.id)
      params.set('sort_dir', activeSort.desc ? 'desc' : 'asc')
    } else if (debouncedQuery) {
      params.set('sort_by', 'relevance')
    } else {
      params.set('sort_by', DEFAULT_SORT[0].id)
      params.set('sort_dir', DEFAULT_SORT[0].desc ? 'desc' : 'asc')
    }
    if (debouncedQuery) params.set('q', debouncedQuery)
    if (category) params.set('cat8_single', category)
    selectedMoods.forEach((m) => params.append('mood', m))
    if (perceivedPace) params.set('perceived_pace', perceivedPace)
    if (plotPace) params.set('plot_pace', plotPace)

    setLoading(true)
    setError('')

    fetch(`${API_BASE_URL}/api/books?${params.toString()}`, { signal: controller.signal })
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        return res.json()
      })
      .then((data) => {
        setRows(Array.isArray(data.items) ? data.items : [])
        setTotal(typeof data.total === 'number' ? data.total : 0)
        setExpanded({})
      })
      .catch((err) => {
        if (err.name === 'AbortError') return
        setError(err.message || 'Failed to load catalog')
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })

    return () => controller.abort()
  }, [
    pagination.pageIndex,
    pagination.pageSize,
    sorting,
    debouncedQuery,
    category,
    selectedMoods,
    perceivedPace,
    plotPace,
  ])

  const loadBookDetail = (bookId) => {
    if (detailCache[bookId] || detailLoading[bookId]) return

    setDetailLoading((prev) => ({ ...prev, [bookId]: true }))
    setDetailError((prev) => ({ ...prev, [bookId]: '' }))

    fetch(`${API_BASE_URL}/api/books/${bookId}`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        return res.json()
      })
      .then((data) => {
        setDetailCache((prev) => ({ ...prev, [bookId]: data }))
      })
      .catch((err) => {
        setDetailError((prev) => ({
          ...prev,
          [bookId]: err.message || 'Failed to load details',
        }))
      })
      .finally(() => {
        setDetailLoading((prev) => ({ ...prev, [bookId]: false }))
      })
  }

  const columns = useMemo(
    () => [
      {
        accessorKey: 'title',
        header: 'Title',
        cell: (info) => <span className="cell-title">{info.getValue()}</span>,
      },
      {
        accessorKey: 'first_author',
        header: 'Author',
        cell: (info) => <span className="cell-muted">{info.getValue() || '—'}</span>,
      },
      {
        accessorKey: 'category',
        header: 'Category',
        cell: (info) => info.getValue() || '—',
      },
      {
        accessorKey: 'cat8_single',
        header: 'Genre',
        cell: (info) => <span className="cell-muted">{info.getValue() || '—'}</span>,
      },
      {
        id: 'mood_weights',
        header: 'Moods',
        enableSorting: false,
        accessorFn: (row) => row.mood_weights,
        cell: (info) => {
          const moods = topMoods(info.getValue())
          if (moods.length === 0) return '—'
          return (
            <div className="mood-pills">
              {moods.map((m) => (
                <span key={m} className="pill">
                  {m}
                </span>
              ))}
            </div>
          )
        },
      },
      {
        accessorKey: 'perceived_pace',
        header: 'Perceived Pace',
        cell: (info) => info.getValue() || '—',
      },
      {
        accessorKey: 'plot_pace',
        header: 'Plot Pace',
        cell: (info) => info.getValue() || '—',
      },
      {
        accessorKey: 'valence',
        header: 'Valence',
        cell: (info) => <span className="cell-num">{formatNumber(info.getValue())}</span>,
      },
      {
        accessorKey: 'arousal',
        header: 'Arousal',
        cell: (info) => <span className="cell-num">{formatNumber(info.getValue())}</span>,
      },
      {
        accessorKey: 'first_list_appearance',
        header: 'First Listed',
        cell: (info) => <span className="cell-num">{info.getValue() || '—'}</span>,
      },
    ],
    [],
  )

  const pageCount = Math.max(1, Math.ceil(total / pagination.pageSize))

  const table = useTable({
    features,
    data: rows,
    columns,
    getRowId: (row) => String(row.hpl_index),
    pageCount,
    manualPagination: true,
    manualSorting: true,
    state: {
      pagination,
      sorting,
      expanded,
    },
    onPaginationChange: setPagination,
    onSortingChange: (updater) => {
      setSorting(updater)
      setPagination((prev) => (prev.pageIndex === 0 ? prev : { ...prev, pageIndex: 0 }))
    },
    onExpandedChange: setExpanded,
  })

  const handleRowToggle = (row) => {
    const bookId = row.original.hpl_index
    const nextExpanded = !expanded[row.id]
    setExpanded((prev) => ({ ...prev, [row.id]: nextExpanded }))
    if (nextExpanded) {
      loadBookDetail(bookId)
    }
  }

  const updateFilter = (setter) => (e) => {
    setter(e.target.value)
    setPagination((prev) => (prev.pageIndex === 0 ? prev : { ...prev, pageIndex: 0 }))
  }

  const toggleMood = (moodName) => {
    setSelectedMoods((prev) =>
      prev.includes(moodName) ? prev.filter((m) => m !== moodName) : [...prev, moodName],
    )
    setPagination((prev) => (prev.pageIndex === 0 ? prev : { ...prev, pageIndex: 0 }))
  }

  const clearMoods = () => {
    setSelectedMoods([])
    setPagination((prev) => (prev.pageIndex === 0 ? prev : { ...prev, pageIndex: 0 }))
  }

  const moodTriggerLabel =
    selectedMoods.length === 0
      ? 'All'
      : selectedMoods.length === 1
        ? selectedMoods[0]
        : `${selectedMoods.length} selected`

  const sortDropdownValue =
    sorting.length === 0
      ? debouncedQuery
        ? 'relevance'
        : 'newest'
      : sorting[0]?.id === 'first_list_appearance'
        ? sorting[0].desc
          ? 'newest'
          : 'oldest'
        : ''

  const handleSortDropdownChange = (e) => {
    const val = e.target.value
    if (val === 'relevance') {
      setSorting([])
    } else if (val === 'newest') {
      setSorting(DEFAULT_SORT)
    } else if (val === 'oldest') {
      setSorting([{ id: 'first_list_appearance', desc: false }])
    } else {
      setSorting([{ id: 'title', desc: false }])
    }
    setPagination((prev) => (prev.pageIndex === 0 ? prev : { ...prev, pageIndex: 0 }))
  }

  const clearFilters = () => {
    prevQueryRef.current = ''
    setSearchInput('')
    setDebouncedQuery('')
    setCategory('')
    setSelectedMoods([])
    setPerceivedPace('')
    setPlotPace('')
    setSorting((prev) => (prev.length === 0 ? DEFAULT_SORT : prev))
    setPagination((prev) => (prev.pageIndex === 0 ? prev : { ...prev, pageIndex: 0 }))
  }

  const hasFilters = Boolean(searchInput || category || selectedMoods.length > 0 || perceivedPace || plotPace)

  return (
    <main className="table-page">
      <div className="table-header">
        <div>
          <h1>Bestsellers Catalog</h1>
        </div>
        <div className="table-meta" data-testid="catalog-total">
          {total.toLocaleString()} {total === 1 ? 'book' : 'books'}
        </div>
      </div>

      <section className="controls-bar" aria-label="Search and filters">
        <div className="control-group control-search">
          <label htmlFor="catalog-search">Search</label>
          <input
            id="catalog-search"
            type="search"
            className="input"
            placeholder="Title, author, subject…"
            value={searchInput}
            onChange={(e) => setSearchInput(e.target.value)}
          />
        </div>

        <div className="control-group">
          <label htmlFor="filter-category">Category</label>
          <select
            id="filter-category"
            className="select"
            value={category}
            onChange={updateFilter(setCategory)}
          >
            <option value="">All</option>
            {CATEGORY_OPTIONS.map((opt) => (
              <option key={opt} value={opt}>
                {opt}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="filter-mood-trigger">Mood</label>
          <button
            id="filter-mood-trigger"
            type="button"
            className="select mood-trigger"
            aria-expanded={moodTrayOpen}
            aria-controls={moodTrayOpen || selectedMoods.length > 0 ? 'mood-pill-tray' : undefined}
            onClick={() => setMoodTrayOpen((open) => !open)}
          >
            <span>{moodTriggerLabel}</span>
            <span aria-hidden="true">{moodTrayOpen ? '▴' : '▾'}</span>
          </button>
        </div>

        <div className="control-group">
          <label htmlFor="filter-perceived-pace">Perceived Pace</label>
          <select
            id="filter-perceived-pace"
            className="select"
            value={perceivedPace}
            onChange={updateFilter(setPerceivedPace)}
          >
            <option value="">All</option>
            {PACE_OPTIONS.map((opt) => (
              <option key={opt} value={opt}>
                {opt}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="filter-plot-pace">Plot Pace</label>
          <select
            id="filter-plot-pace"
            className="select"
            value={plotPace}
            onChange={updateFilter(setPlotPace)}
          >
            <option value="">All</option>
            {PACE_OPTIONS.map((opt) => (
              <option key={opt} value={opt}>
                {opt}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="sort-appearance">Sort by</label>
          <select
            id="sort-appearance"
            className="select"
            value={sortDropdownValue}
            onChange={handleSortDropdownChange}
          >
            {debouncedQuery && <option value="relevance">Relevance</option>}
            <option value="newest">Newest</option>
            <option value="oldest">Oldest</option>
            <option value="">Title</option>
          </select>
        </div>

        {hasFilters && (
          <button type="button" className="btn" onClick={clearFilters}>
            Clear
          </button>
        )}
      </section>

      {(moodTrayOpen || selectedMoods.length > 0) && (
        <section
          id="mood-pill-tray"
          className="mood-tray"
          aria-label="Mood filter options"
        >
          {moodTrayOpen ? (
            <>
              <div className="mood-tray-pills">
                {availableMoods.length === 0 ? (
                  <span className="cell-muted">No mood options available.</span>
                ) : (
                  availableMoods.map((m) => {
                    const active = selectedMoods.includes(m)
                    return (
                      <button
                        key={m}
                        type="button"
                        className={`pill mood-chip ${active ? 'active' : ''}`}
                        aria-pressed={active}
                        onClick={() => toggleMood(m)}
                      >
                        {m}
                        {active && (
                          <span className="mood-chip-close" aria-hidden="true">
                            ×
                          </span>
                        )}
                      </button>
                    )
                  })
                )}
              </div>

              <div className="mood-tray-actions">
                <button
                  type="button"
                  className="btn"
                  disabled={selectedMoods.length === 0}
                  onClick={clearMoods}
                >
                  {selectedMoods.length > 0 ? `Clear (${selectedMoods.length})` : 'Clear'}
                </button>
                <button
                  type="button"
                  className="btn"
                  onClick={() => setMoodTrayOpen(false)}
                >
                  Collapse Moods
                </button>
              </div>
            </>
          ) : (
            <div className="mood-tray-collapsed">
              <div className="mood-tray-pills">
                {selectedMoods.map((m) => (
                  <button
                    key={m}
                    type="button"
                    className="pill mood-chip active"
                    aria-label={`Remove mood ${m}`}
                    onClick={() => toggleMood(m)}
                  >
                    {m}
                    <span className="mood-chip-close" aria-hidden="true">
                      ×
                    </span>
                  </button>
                ))}
              </div>
              <button type="button" className="btn" onClick={clearMoods}>
                {`Clear (${selectedMoods.length})`}
              </button>
            </div>
          )}
        </section>
      )}

      <section className="table-card" aria-label="Catalog table">
        <div className="table-scroll">
          <table className="catalog-table">
            <thead>
              {table.getHeaderGroups().map((headerGroup) => (
                <tr key={headerGroup.id}>
                  {headerGroup.headers.map((header) => {
                    const canSort = header.column.getCanSort()
                    const sorted = header.column.getIsSorted()
                    return (
                      <th
                        key={header.id}
                        aria-sort={
                          sorted === 'asc'
                            ? 'ascending'
                            : sorted === 'desc'
                              ? 'descending'
                              : 'none'
                        }
                      >
                        {canSort ? (
                          <button
                            type="button"
                            className="sort-btn"
                            onClick={header.column.getToggleSortingHandler()}
                          >
                            {flexRender(header.column.columnDef.header, header.getContext())}
                            <span aria-hidden="true">
                              {sorted === 'asc' ? '↑' : sorted === 'desc' ? '↓' : ''}
                            </span>
                          </button>
                        ) : (
                          flexRender(header.column.columnDef.header, header.getContext())
                        )}
                      </th>
                    )
                  })}
                </tr>
              ))}
            </thead>
            <tbody>
              {error ? (
                <tr>
                  <td colSpan={columns.length} className="table-state table-error" role="alert">
                    Failed to load catalog: {error}
                  </td>
                </tr>
              ) : loading && rows.length === 0 ? (
                <tr>
                  <td colSpan={columns.length} className="table-state" role="status">
                    Loading catalog…
                  </td>
                </tr>
              ) : rows.length === 0 ? (
                <tr>
                  <td colSpan={columns.length} className="table-state">
                    No books match your filters.
                  </td>
                </tr>
              ) : (
                table.getRowModel().rows.map((row) => {
                  const bookId = row.original.hpl_index
                  const isExpanded = Boolean(expanded[row.id])
                  return (
                    <Fragment key={row.id}>
                      <tr
                        className={`catalog-row ${isExpanded ? 'expanded' : ''}`}
                        aria-expanded={isExpanded}
                        tabIndex={0}
                        onClick={() => handleRowToggle(row)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault()
                            handleRowToggle(row)
                          }
                        }}
                      >
                        {row.getAllCells().map((cell) => (
                          <td key={cell.id}>
                            {flexRender(cell.column.columnDef.cell, cell.getContext())}
                          </td>
                        ))}
                      </tr>
                      {isExpanded && (
                        <tr className="detail-row">
                          <td colSpan={columns.length}>
                            <BookDetailCard
                              book={detailCache[bookId]}
                              loading={Boolean(detailLoading[bookId])}
                              error={detailError[bookId]}
                            />
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  )
                })
              )}
            </tbody>
          </table>
        </div>

        <div className="pagination-bar">
          <div>
            Page {pagination.pageIndex + 1} of {pageCount}
          </div>
          <div className="pagination-controls">
            <button
              type="button"
              className="btn"
              disabled={pagination.pageIndex === 0 || loading}
              onClick={() => table.previousPage()}
            >
              Previous
            </button>
            <button
              type="button"
              className="btn"
              disabled={pagination.pageIndex + 1 >= pageCount || loading}
              onClick={() => table.nextPage()}
            >
              Next
            </button>
          </div>
        </div>
      </section>
    </main>
  )
}
