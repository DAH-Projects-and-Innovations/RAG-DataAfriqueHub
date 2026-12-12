/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        // Charte Graphique Data Afrique Hub
        brand: {
          primary: '#136FEC',     // Bleu officiel Data Afrique Hub
          primaryDeep: '#0B55BF', // Bleu profond (survol / dégradé charte)
          accent: '#F76625',      // Orange officiel Data Afrique Hub
          accentDeep: '#D95216',  // Orange profond (survol)
          dark: '#000000',        // Noir officiel
          light: '#FFFFFF',       // Blanc officiel
        }
      },
      fontFamily: {
        sans: ['"Open Sans"', 'system-ui', 'sans-serif'],
        display: ['"Open Sans"', 'system-ui', 'sans-serif'],
        body: ['"Inter"', 'system-ui', 'sans-serif'],
      }
    },
  },
  plugins: [],
}