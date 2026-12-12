import React, { useState, useEffect, useCallback, useRef } from 'react';
import { Send, Square, Upload, Database, ChevronLeft, ChevronRight, X, FileText, Play, Copy, Check } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import Swal from 'sweetalert2';
import LogoAfriqueHub from './assets/logo-afrique-hub.jpg';
import SymbolAfriqueHub from './assets/symbol-afrique-hub.png';
import { apiService } from './services/api';

function safeParseArray(key) {
  try {
    const saved = localStorage.getItem(key);
    if (!saved) return [];
    const parsed = JSON.parse(saved);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    try { localStorage.removeItem(key); } catch { /* storage unavailable */ }
    return [];
  }
}

function App() {
  // --- ÉTATS ---
  const [messages, setMessages] = useState(() => safeParseArray('chat_history'));

  const [uploadedFiles, setUploadedFiles] = useState(() => safeParseArray('indexed_files'));

  const [input, setInput] = useState('');
  const [isSidebarOpen, setIsSidebarOpen] = useState(true);
  const [isTyping, setIsTyping] = useState(false);
  const [error, setError] = useState(null);

  // ÉTATS FICHIERS
  const [filesToUpload, setFilesToUpload] = useState([]);
  const [isUploading, setIsUploading] = useState(false);

  // CONFIGURATION RAG
  const [availableModels, setAvailableModels] = useState([]);
  const [selectedModelId, setSelectedModelId] = useState('');
  const [rerankEnabled, setRerankEnabled] = useState(true);

  // Chargement des modèles disponibles depuis le backend au montage
  useEffect(() => {
    apiService.getModels()
      .then((models) => {
        setAvailableModels(models);
        const defaultModel = models.find(m => m.default) || models[0];
        if (defaultModel) setSelectedModelId(defaultModel.id);
      })
      .catch(() => {
        // Fallback si le backend n'est pas encore disponible
        setAvailableModels([{ id: 'default', label: 'Modèle par défaut', default: true }]);
        setSelectedModelId('default');
      });
  }, []);

  // SOURCES ÉTENDUES — Set des IDs de messages dont on affiche toutes les sources
  const [expandedSources, setExpandedSources] = useState(new Set());
  const toggleSources = (id) =>
    setExpandedSources(prev => {
      const next = new Set(prev);
      next.has(id) ? next.delete(id) : next.add(id);
      return next;
    });

  // COPIER RÉPONSE
  const [copiedId, setCopiedId] = useState(null);
  const handleCopy = useCallback((id, content) => {
    navigator.clipboard.writeText(content).then(() => {
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 2000);
    });
  }, []);

  // LOGIQUE D'UPLOAD

  const handleFileSelection = (event) => {
    const selectedFiles = Array.from(event.target.files);
    setFilesToUpload(prev => [...prev, ...selectedFiles]);
    event.target.value = null;
  };

  const removeFileFromQueue = (index) => {
    setFilesToUpload(prev => prev.filter((_, i) => i !== index));
  };

  const processIngestion = async () => {
    if (filesToUpload.length === 0) return;
    setIsUploading(true);
    let successCount = 0;

    try {
      for (const file of filesToUpload) {
        try {
          const response = await apiService.uploadFile(file);
          if (response && response.status === "success") {
            setUploadedFiles(prev => [...prev, { name: file.name, size: file.size }]);
            successCount++;
          }
        } catch (fileErr) {
          console.error(`Erreur pour le fichier ${file.name}:`, fileErr);
          // On continue avec le fichier suivant même si celui-ci échoue
        }
      }

      if (successCount > 0) {
        Swal.fire({
          title: 'Documents Indexés !',
          text: `${successCount} fichiers ont été ajoutés.`,
          icon: 'success',
          confirmButtonColor: '#136FEC'
        });
        setFilesToUpload([]);
      } else {
        Swal.fire({
          title: 'Échec',
          text: "Aucun fichier n'a pu être indexé.",
          icon: 'warning',
          confirmButtonColor: '#F76625'
        });
      }
    } catch (err) {
      console.error("Erreur globale ingestion:", err);
    } finally {
      setIsUploading(false);
    }
  };


  const [streamingId, setStreamingId] = useState(null);
  const abortControllerRef = useRef(null);
  const stoppedRef = useRef(false);
  const textareaRef = useRef(null);

  // SAUVEGARDE AUTOMATIQUE — Fix issue #20
  // On évite d'écrire dans localStorage à chaque caractère du streaming.
  // On persiste uniquement quand le streaming est terminé (streamingId === null),
  // avec un debounce de 500 ms pour absorber les mises à jour rapides restantes.
  useEffect(() => {
    if (streamingId !== null) return; // streaming en cours → on ne persiste pas
    const timer = setTimeout(() => {
      localStorage.setItem('chat_history', JSON.stringify(messages.slice(-50)));
    }, 500);
    return () => clearTimeout(timer);
  }, [messages, streamingId]);

  useEffect(() => {
    localStorage.setItem('indexed_files', JSON.stringify(uploadedFiles));
  }, [uploadedFiles]);

  const handleStop = () => {
    stoppedRef.current = true;
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    setIsTyping(false);
    setStreamingId(null);
  };

  const handleSendMessage = async () => {
    if (!input.trim() || isTyping) return;

    const userId = `user-${Date.now()}`;
    const assistantId = `assistant-${Date.now()}`;
    const currentInput = input;
    abortControllerRef.current = new AbortController();
    stoppedRef.current = false;
    // Ne conserver que le dernier message de l'assistant et le dernier message de l'utilisateur
    const historySnapshot = [];
    const rev = [...messages].slice().reverse();
    const lastAssistant = rev.find(m => m.role === 'assistant');
    const lastUser = rev.find(m => m.role === 'user');
    // Ordre correct : user puis assistant (le LLM attend cet ordre)
    if (lastUser) historySnapshot.push({ role: 'user', content: lastUser.content });
    if (lastAssistant) historySnapshot.push({ role: 'assistant', content: lastAssistant.content });

    // 1. Reset UI
    setInput('');
    if (textareaRef.current) textareaRef.current.style.height = 'auto';
    setIsTyping(true);

    // 2. Ajouter le message utilisateur
    setMessages(prev => [...prev, { id: userId, role: 'user', content: currentInput }]);

    try {
      const data = await apiService.askQuestion(currentInput, historySnapshot, {
        modelId: selectedModelId,
        useReranker: rerankEnabled,
        signal: abortControllerRef.current?.signal,
      });

      // 3. Créer la bulle assistant VIDE
      setMessages(prev => [...prev, {
        id: assistantId,
        role: 'assistant',
        content: '',
        sources: data.sources
      }]);


      // 4. Simuler le streaming en affichant progressivement la réponse
      const fullResponse = data.answer;

      setStreamingId(assistantId);

      for (let i = 0; i < fullResponse.length; i++) {
        // Fix issue #19: break out of the typing loop if the user clicked Stop
        if (stoppedRef.current) break;

        const char = fullResponse[i];

        setMessages(prev =>
          prev.map(msg =>
            msg.id === assistantId
              ? { ...msg, content: msg.content + char }
              : msg
          )
        );

        await new Promise(r => setTimeout(r, 18));
      }

      setIsTyping(false);
      setStreamingId(null);

    } catch (err) {
      if (err.name === 'AbortError') {
        // Annulation volontaire — pas d'erreur à afficher
      } else {
        console.error(err);
        // Le backend renvoie désormais un détail structuré (502/503) au lieu d'un faux succès
        const apiMessage = err.response?.data?.detail?.message;
        setError(apiMessage ? `Erreur du serveur : ${apiMessage}` : "Erreur de connexion.");
      }
      setIsTyping(false);
      setStreamingId(null);
      abortControllerRef.current = null;
    }
  };

  const messagesEndRef = React.useRef(null);
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // LOGIQUE DE SUPPRESSION
  const handleDeleteFile = async (fileName) => {
    const result = await Swal.fire({
      title: 'Supprimer le document ?',
      text: `"${fileName}" sera retiré de la base de connaissances.`,
      icon: 'warning',
      showCancelButton: true,
      confirmButtonColor: '#F76625',
      cancelButtonColor: '#136FEC',
      confirmButtonText: 'Supprimer',
      cancelButtonText: 'Annuler'
    });

    if (result.isConfirmed) {
      try {
        await apiService.deleteFile(fileName);
        setUploadedFiles(prev => prev.filter(f => f.name !== fileName));
        Swal.fire({
          title: 'Supprimé !',
          text: 'Le fichier a été retiré.',
          icon: 'success',
          confirmButtonColor: '#136FEC'
        });
      } catch {
        Swal.fire({
          title: 'Erreur',
          text: 'Impossible de supprimer le fichier côté serveur.',
          icon: 'error',
          confirmButtonColor: '#F76625'
        });
      }
    }
  };

  const clearChat = () => {
    setMessages([]);
    localStorage.removeItem('chat_history');
  };

  return (
    <div className="flex h-screen bg-white text-black overflow-hidden relative font-body">

      {/* OVERLAY MOBILE */}
      {isSidebarOpen && (
        <div
          className="fixed inset-0 bg-black/35 z-30 lg:hidden backdrop-blur-[2px]"
          onClick={() => setIsSidebarOpen(false)}
        />
      )}

      {/* SIDEBAR — Fond blanc pur conforme à la charte (Section 06.1) */}
      <aside className={`
        fixed inset-y-0 left-0 z-40 w-80 bg-white border-r border-black/10 flex flex-col transform transition-transform duration-300 ease-in-out
        ${isSidebarOpen ? 'translate-x-0' : '-translate-x-full'}
        lg:relative lg:translate-x-0 ${!isSidebarOpen && 'lg:hidden'}
      `}>
        {/* EN-TÊTE LOGO — Largeur >= 160 px & zone de protection préservée (Sections 03 & 04) */}
        <div className="px-6 pt-5 pb-4 border-b border-black/10 bg-white shrink-0">
          <div className="w-[208px] aspect-[2/1] overflow-hidden mx-auto">
            <img
              src={LogoAfriqueHub}
              alt="Data Afrique Hub"
              className="w-full h-full object-cover object-center select-none"
            />
          </div>
        </div>

        <div className="flex-1 overflow-y-auto px-6 py-5 space-y-6 custom-scrollbar">

          {/* SECTION UPLOAD */}
          <div>
            <h3 className="font-display text-xs font-bold uppercase text-black/60 mb-3 tracking-wider flex items-center gap-2">
              <span className="text-dah-blue">01 /</span> Documents
            </h3>
            <label className="flex flex-col items-center justify-center w-full h-24 border-2 border-dashed border-black/15 rounded-2xl cursor-pointer hover:border-dah-blue hover:bg-dah-blue/5 transition-all mb-4 group">
              <Upload className="text-dah-blue/70 group-hover:text-dah-blue mb-1.5 transition-colors" size={20} />
              <span className="font-body text-xs text-black/65 font-medium">Glissez vos fichiers ici</span>
              <input type="file" className="hidden" multiple onChange={handleFileSelection} disabled={isUploading} />
            </label>

            {/* File d'attente (Orange officiel DAH #F76625) */}
            {filesToUpload.length > 0 && (
              <div className="mb-4 animate-in slide-in-from-bottom-2">
                <p className="font-display text-[11px] font-bold text-dah-orange uppercase mb-2 flex items-center justify-between tracking-wide">
                  À envoyer
                  <span className="px-1.5 py-0.5 rounded-md bg-dah-orange/15 text-dah-orange">{filesToUpload.length}</span>
                </p>
                <div className="space-y-1.5 max-h-32 overflow-y-auto mb-2.5 pr-1 custom-scrollbar">
                  {filesToUpload.map((file, idx) => (
                    <div key={idx} className="flex items-center gap-2 p-2 bg-dah-orange/8 border border-dah-orange/25 rounded-lg text-xs text-black">
                      <FileText size={14} className="text-dah-orange shrink-0" />
                      <span className="truncate flex-1 font-medium">{file.name}</span>
                      <button
                        type="button"
                        onClick={() => removeFileFromQueue(idx)}
                        className="text-black/40 hover:text-dah-orange transition-colors"
                        aria-label={`Retirer ${file.name}`}
                      >
                        <X size={14} />
                      </button>
                    </div>
                  ))}
                </div>
                <button
                  onClick={processIngestion}
                  disabled={isUploading}
                  className="w-full py-2.5 bg-dah-blue text-white rounded-xl font-display text-xs font-semibold flex items-center justify-center gap-2 hover:bg-dah-blue-deep transition-colors disabled:opacity-60 cursor-pointer"
                >
                  {isUploading ? "Indexation en cours..." : <><Play size={12}/> Indexer dans la base</>}
                </button>
              </div>
            )}

            {/* Déjà Indexés */}
            {uploadedFiles.length > 0 && (
              <div className="pt-4 border-t border-black/10">
                <p className="font-display text-[11px] font-bold text-black/50 uppercase mb-2 tracking-wide">Base de données</p>
                <div className="space-y-1.5">
                  {uploadedFiles.map((f, i) => (
                    <div key={i} className="flex items-center gap-2 p-2 bg-black/[0.025] border border-black/10 rounded-lg text-xs text-black/80">
                      <Database size={13} className="text-dah-blue shrink-0"/>
                      <span className="truncate flex-1">{f.name}</span>

                      <button
                        onClick={() => handleDeleteFile(f.name)}
                        className="p-1 text-black/40 hover:text-dah-orange transition-colors cursor-pointer"
                        title="Supprimer de l'index"
                        aria-label={`Supprimer ${f.name}`}
                      >
                        <X size={14} />
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* CONFIGURATION */}
          <div className="pt-4 border-t border-black/10">
            <h3 className="font-display text-xs font-bold uppercase text-black/60 mb-3 tracking-wider flex items-center gap-2">
              <span className="text-dah-orange">02 /</span> Modèle IA
            </h3>
            <select
              className="w-full p-2.5 bg-white border border-black/15 rounded-xl font-body text-sm text-black focus:ring-2 focus:ring-dah-blue/25 focus:border-dah-blue outline-none transition-all"
              value={selectedModelId}
              onChange={(e) => setSelectedModelId(e.target.value)}
              disabled={availableModels.length === 0}
            >
              {availableModels.length === 0 && (
                <option value="">Chargement…</option>
              )}
              {availableModels.map((m) => (
                <option key={m.id} value={m.id}>{m.label}</option>
              ))}
            </select>

            <label htmlFor="rerank" className="mt-3 flex items-center gap-2.5 p-2.5 bg-black/[0.025] rounded-xl border border-black/10 cursor-pointer hover:border-dah-blue/40 transition-colors">
              <input
                type="checkbox"
                id="rerank"
                checked={rerankEnabled}
                onChange={(e) => setRerankEnabled(e.target.checked)}
                className="accent-dah-blue w-4 h-4 cursor-pointer"
              />
              <span className="font-body text-sm font-medium text-black/80">Re-ranking activé</span>
            </label>
          </div>
        </div>

        {/* PIED DE SIDEBAR — Rappel identité */}
        <div className="px-6 py-3 border-t border-black/10 bg-white flex items-center justify-between shrink-0">
          <span className="font-display text-[11px] font-bold tracking-wider text-black/45 uppercase">Data Afrique Hub</span>
          <div className="flex items-center gap-1.5" aria-hidden="true">
            <span className="w-2 h-2 bg-dah-blue rounded-[2px]" />
            <span className="w-2 h-2 bg-dah-orange rounded-[2px]" />
          </div>
        </div>
      </aside>

      {/* MAIN CONTENT */}
      <main className="flex-1 flex flex-col min-w-0 bg-[#F5F8FD] relative">
        {/* LISERÉ IDENTITÉ CHARTE */}
        <div className="h-[3px] w-full flex shrink-0" aria-hidden="true">
          <div className="flex-1 bg-dah-blue" />
          <div className="w-28 bg-dah-orange" />
        </div>

        {/* HEADER */}
        <header className="h-16 bg-white border-b border-black/10 px-4 lg:px-6 flex items-center gap-3 shrink-0">
          <button
            onClick={() => setIsSidebarOpen(!isSidebarOpen)}
            className="p-2 bg-dah-blue text-white rounded-xl hover:bg-dah-blue-deep transition-colors shrink-0 cursor-pointer"
            aria-label={isSidebarOpen ? "Fermer le panneau latéral" : "Ouvrir le panneau latéral"}
            title={isSidebarOpen ? "Fermer le panneau" : "Ouvrir le panneau"}
          >
            {isSidebarOpen ? <ChevronLeft size={18} /> : <ChevronRight size={18} />}
          </button>

          <div className="flex items-center gap-2.5 min-w-0">
            <h1 className="font-display font-semibold text-black truncate text-sm md:text-base">
              Assistant pour répondre à vos questions
            </h1>
            <span className="hidden sm:inline-flex items-center px-2 py-0.5 rounded-md bg-dah-blue/10 text-dah-blue font-display text-[11px] font-bold tracking-wide shrink-0">
              RAG
            </span>
          </div>

          <button
            onClick={clearChat}
            className="ml-auto font-body text-xs font-medium text-black/55 hover:text-dah-orange transition-colors shrink-0 cursor-pointer"
          >
            Effacer la discussion
          </button>
        </header>

        {/* ERREUR */}
        {error && (
          <div className="mx-4 mt-4 p-3 bg-dah-orange/10 border border-dah-orange/30 text-dah-orange-deep rounded-xl flex items-center justify-between text-xs font-body">
            <span>{error}</span>
            <button
              type="button"
              onClick={() => setError(null)}
              className="p-0.5 hover:text-black transition-colors cursor-pointer"
              aria-label="Fermer l'alerte"
            >
              <X size={14} />
            </button>
          </div>
        )}

        {/* ZONE DE CHAT */}
        <section className="flex-1 overflow-y-auto p-4 md:p-8 space-y-6 custom-scrollbar">
          {messages.length === 0 && (
            <div className="h-full flex items-center justify-center">
              <div className="bg-white border border-black/10 rounded-2xl p-8 md:p-10 max-w-xl w-full text-center">
                <div className="w-[220px] aspect-[2/1] overflow-hidden mx-auto mb-5">
                  <img
                    src={LogoAfriqueHub}
                    alt="Data Afrique Hub"
                    className="w-full h-full object-cover object-center select-none"
                  />
                </div>
                <div className="w-12 h-0.5 bg-dah-orange mx-auto mb-5" aria-hidden="true" />
                <h2 className="dah-h3 font-semibold text-black mb-2">
                  Posez une question sur vos documents
                </h2>
                <p className="dah-body text-black/65 max-w-md mx-auto mb-6">
                  Importez vos documents dans le panneau latéral et interrogez votre base de connaissances en langage naturel.
                </p>
                <div className="flex flex-wrap items-center justify-center gap-2">
                  <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-dah-blue/10 text-dah-blue border border-dah-blue/20 dah-caption font-medium">
                    <span className="w-1.5 h-1.5 bg-dah-blue rounded-[1px]" />
                    Indexation documentaire
                  </span>
                  <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-dah-orange/10 text-dah-orange border border-dah-orange/20 dah-caption font-medium">
                    <span className="w-1.5 h-1.5 bg-dah-orange rounded-[1px]" />
                    Re-ranking sémantique
                  </span>
                  <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-black/[0.04] text-black/75 border border-black/10 dah-caption font-medium">
                    <span className="w-1.5 h-1.5 bg-black rounded-[1px]" />
                    Réponses sourcées
                  </span>
                </div>
              </div>
            </div>
          )}

          {messages.map((m) => (
            <div key={m.id} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'} animate-in fade-in slide-in-from-bottom-2`}>
              <div className={`max-w-[90%] md:max-w-2xl p-4 md:p-5 rounded-2xl text-sm leading-relaxed
                ${m.role === 'user'
                  ? 'dah-blue-gradient text-white rounded-tr-sm shadow-sm'
                  : 'bg-white border border-black/10 text-black rounded-tl-sm shadow-xs'}`}>
                <div className="flex items-start gap-3">
                  {/* Symbole seul pour les formats réduits (Charte Section 04) */}
                  {m.role === 'assistant' && (
                    <div className="mt-0.5 w-7 h-7 rounded-lg bg-white border border-black/10 flex items-center justify-center shrink-0 p-1">
                      <img
                        src={SymbolAfriqueHub}
                        alt="Data Afrique Hub"
                        className="w-full h-full object-contain select-none"
                      />
                    </div>
                  )}

                  <div className="flex-1 min-w-0">
                    {m.role === 'assistant' ? (
                      <>
                        <div className="markdown">
                          <ReactMarkdown remarkPlugins={[remarkGfm]}>
                            {m.content}
                          </ReactMarkdown>
                        </div>
                        {/* Curseur streaming */}
                        {m.id === streamingId && (
                          <span className="inline-block w-2 h-4 ml-1 bg-dah-blue animate-pulse align-middle" />
                        )}
                      </>
                    ) : (
                      <div className="whitespace-pre-wrap font-body text-[15px] leading-relaxed">{m.content}</div>
                    )}
                  </div>

                  {/* Bouton copier (assistant seulement, hors streaming) */}
                  {m.role === 'assistant' && m.id !== streamingId && m.content && (
                    <button
                      onClick={() => handleCopy(m.id, m.content)}
                      className="shrink-0 mt-1 p-1.5 rounded-lg text-black/35 hover:text-dah-blue hover:bg-dah-blue/8 transition-colors cursor-pointer"
                      title="Copier la réponse"
                      aria-label="Copier la réponse"
                    >
                      {copiedId === m.id
                        ? <Check size={14} className="text-dah-blue" />
                        : <Copy size={14} />}
                    </button>
                  )}
                </div>

                {/* Sources avec score et pagination */}
                {m.sources && m.sources.length > 0 && (
                  <div className="mt-3 pt-3 border-t border-black/10">
                    <div className="flex flex-wrap gap-1.5">
                      {(expandedSources.has(m.id) ? m.sources : m.sources.slice(0, 3)).map((source, idx) => {
                        const score = source.metadata?.score ?? source.score;
                        const pct = score != null ? Math.round(score * 100) : null;
                        return (
                          <div key={idx} className="flex items-center gap-1.5 bg-dah-blue/10 text-dah-blue border border-dah-blue/20 px-2.5 py-0.5 rounded-full font-body text-[11px] font-medium">
                            <FileText size={10} className="shrink-0" />
                            <span>{source.metadata?.filename || source.metadata?.source || "Source"}</span>
                            {pct != null && (
                              <span className="text-dah-orange font-semibold">{pct}%</span>
                            )}
                          </div>
                        );
                      })}
                    </div>
                    {m.sources.length > 3 && (
                      <button
                        onClick={() => toggleSources(m.id)}
                        className="mt-2 font-body text-xs text-dah-blue hover:text-dah-orange font-medium transition-colors cursor-pointer"
                      >
                        {expandedSources.has(m.id)
                          ? "Voir moins"
                          : `+${m.sources.length - 3} source${m.sources.length - 3 > 1 ? "s" : ""}`}
                      </button>
                    )}
                  </div>
                )}
              </div>

            </div>
          ))}
          {isTyping && (
            <div className="flex justify-start">
              <div className="bg-white border border-black/10 px-4 py-3 rounded-2xl flex gap-2.5 items-center text-black/60 font-body text-xs">
                <span className="flex gap-1">
                  <span className="w-1.5 h-1.5 bg-dah-blue rounded-[2px] animate-bounce"></span>
                  <span className="w-1.5 h-1.5 bg-dah-orange rounded-[2px] animate-bounce [animation-delay:0.2s]"></span>
                  <span className="w-1.5 h-1.5 bg-dah-blue rounded-[2px] animate-bounce [animation-delay:0.4s]"></span>
                </span>
                Analyse en cours...
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </section>

        {/* FOOTER / INPUT */}
        <footer className="p-4 bg-white border-t border-black/10 shrink-0">
          <div className="max-w-4xl mx-auto flex gap-2 items-end bg-black/[0.03] p-2 rounded-2xl border border-black/15 focus-within:bg-white focus-within:border-dah-blue focus-within:ring-2 focus-within:ring-dah-blue/20 transition-all">
            <textarea
              ref={textareaRef}
              className="flex-1 p-2 bg-transparent outline-none font-body text-[15px] text-black placeholder:text-black/40 resize-none max-h-32"
              placeholder="Écrivez votre message..."
              rows="1"
              value={input}
              onChange={(e) => {
                setInput(e.target.value);
                e.target.style.height = 'auto';
                e.target.style.height = `${e.target.scrollHeight}px`;
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  handleSendMessage();
                }
              }}
            />
            {isTyping ? (
              <button
                onClick={handleStop}
                className="p-3 bg-dah-orange text-white rounded-xl hover:bg-dah-orange-deep active:scale-95 transition-all cursor-pointer"
                title="Arrêter la génération"
                aria-label="Arrêter la génération"
              >
                <Square size={18} />
              </button>
            ) : (
              <button
                onClick={handleSendMessage}
                disabled={!input.trim()}
                className="p-3 bg-dah-blue text-white rounded-xl hover:bg-dah-blue-deep active:scale-95 transition-all disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
                title="Envoyer"
                aria-label="Envoyer"
              >
                <Send size={18} />
              </button>
            )}
          </div>
        </footer>
      </main>
    </div>
  );
}

export default App;
