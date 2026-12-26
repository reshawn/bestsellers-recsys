/**
 * Editable route and external link constants driven by VITE_* environment variables.
 */
export const LINKS = {
  tableRoute: import.meta.env.VITE_TABLE_ROUTE || '/table',
  buyMeACoffeeUrl:
    import.meta.env.VITE_BUY_ME_A_COFFEE_URL || 'https://buymeacoffee.com/your-handle',
  academicPaperUrl:
    import.meta.env.VITE_ACADEMIC_PAPER_URL || 'https://example.com/paper',
  notionPromptsUrl:
    import.meta.env.VITE_NOTION_PROMPTS_URL || 'https://www.notion.so/your-prompts',
}
