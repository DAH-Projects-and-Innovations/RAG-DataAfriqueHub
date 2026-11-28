import React, { useState, useEffect, useCallback, useRef } from 'react';
import { Send, Square, Upload, Database, ChevronLeft, ChevronRight, X, FileText, Play, Copy, Check } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import Swal from 'sweetalert2';
import LogoAfriqueHub from './assets/logo-afrique-hub.jpeg';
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
  //const [uploadedFiles, setUploadedFiles] = useState([]);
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

  //LOGIQUE D'UPLOAD

  const handleFileSelection = (event) => {
    const selectedFiles = Array.from(event.target.files);
    setFilesToUpload(prev => [...prev, ...selectedFiles]);
    event.target.value = null;
  };

  const removeFileFromQueue = (index) => {
    setFilesToUpload(prev => prev.filter((_, i) => i !== index));
  };

  /*const processIngestion = async () => {
    if (filesToUpload.length === 0) return;
    setIsUploading(true);
    let successCount = 0;

    try {
      for (const file of filesToUpload) {
        await apiService.uploadFile(file);
        setUploadedFiles(prev => [...prev, { name: file.name, size: file.size }]);
        successCount++;
      }

      Swal.fire({
        title: 'Documents Indexés !',
        text: `${successCount} fichiers ont été ajoutés à la base de connaissances.`,
        icon: 'success',
        confirmButtonColor: '#2563eb'
      });
      setFilesToUpload([]);
    } catch (err) {
      Swal.fire({ title: 'Erreur', text: "Impossible d'indexer les documents.", icon: 'error' });
    } finally {
      setIsUploading(false);
    }
  };*/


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
          confirmButtonColor: '#2563eb'
        });
        setFilesToUpload([]);
      } else {
        Swal.fire({ title: 'Échec', text: "Aucun fichier n'a pu être indexé.", icon: 'warning' });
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

  //  SAUVEGARDE AUTOMATIQUE — Fix issue #20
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
        setError("Erreur de connexion.");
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

  //  LOGIQUE DE SUPPRESSION
  const handleDeleteFile = async (fileName) => {
    const result = await Swal.fire({
      title: 'Supprimer le document ?',
      text: `"${fileName}" sera retiré de la base de connaissances.`,
      icon: 'warning',
      showCancelButton: true,
      confirmButtonColor: '#d33',
      confirmButtonText: 'Supprimer',
      cancelButtonText: 'Annuler'
    });

    if (result.isConfirmed) {
      try {
        // APPEL API (Important : voir section Backend plus bas)
        await apiService.deleteFile(fileName);
        setUploadedFiles(prev => prev.filter(f => f.name !== fileName));
        Swal.fire('Supprimé !', 'Le fichier a été retiré.', 'success');
      } catch {
        Swal.fire('Erreur', 'Impossible de supprimer le fichier côté serveur.', 'error');
      }
    }
  };

  const clearChat = () => {
    setMessages([]);
    localStorage.removeItem('chat_history');
  };

  return (
    <div className="flex h-screen bg-slate-50 text-slate-900 overflow-hidden relative font-sans">

      {/* BOUTON TOGGLE SIDEBAR */}
      <button
        onClick={() => setIsSidebarOpen(!isSidebarOpen)}
        className={`fixed top-3 z-50 p-2 bg-blue-600 text-white rounded-full shadow-xl transition-all duration-300 hover:bg-blue-700
          ${isSidebarOpen ? 'left-72' : 'left-4'}`}
      >
        {isSidebarOpen ? <ChevronLeft size={20} /> : <ChevronRight size={20} />}
      </button>

      {/* OVERLAY MOBILE */}
      {isSidebarOpen && (
        <div
          className="fixed inset-0 bg-black/30 z-30 lg:hidden backdrop-blur-sm"
          onClick={() => setIsSidebarOpen(false)}
        />
      )}

      {/* SIDEBAR */}
      <aside className={`
        fixed inset-y-0 left-0 z-40 w-80 bg-white border-r border-slate-200 p-6 transform transition-transform duration-300 ease-in-out
        ${isSidebarOpen ? 'translate-x-0' : '-translate-x-full'}
        lg:relative lg:translate-x-0 ${!isSidebarOpen && 'lg:hidden'}
      `}>
        <div className="flex items-center gap-2 font-bold text-xl text-blue-600 mb-8">
          <img src={LogoAfriqueHub} alt="Logo" className="w-10 h-10 object-contain" />
          <span className="truncate">RAG Data Afrique Hub</span>
        </div>

        <div className="space-y-6 overflow-y-auto max-h-[calc(100vh-120px)] pr-2 custom-scrollbar">

          {/* SECTION UPLOAD */}
          <div>
            <h3 className="text-xs font-bold uppercase text-slate-400 mb-3 tracking-wider">Documents</h3>
            <label className="flex flex-col items-center justify-center w-full h-24 border-2 border-dashed border-slate-200 rounded-2xl cursor-pointer hover:border-blue-400 hover:bg-blue-50 transition-all mb-4">
              <Upload className="text-slate-400 mb-1" size={20} />
              <span className="text-[11px] text-slate-500 font-medium">Glissez vos fichiers ici</span>
              <input type="file" className="hidden" multiple onChange={handleFileSelection} disabled={isUploading} />
            </label>

            {/* File d'attente (Orange) */}
            {filesToUpload.length > 0 && (
              <div className="mb-4 animate-in slide-in-from-bottom-2">
                <p className="text-[10px] font-bold text-orange-600 uppercase mb-2 flex justify-between">
                  À envoyer <span>{filesToUpload.length}</span>
                </p>
                <div className="space-y-1 max-h-32 overflow-y-auto mb-2">
                  {filesToUpload.map((file, idx) => (
                    <div key={idx} className="flex items-center gap-2 p-2 bg-orange-50 border border-orange-100 rounded-lg text-[11px]">
                      <FileText size={14} className="text-orange-400" />
                      <span className="truncate flex-1 font-medium">{file.name}</span>
                      <X size={14} className="text-slate-400 hover:text-red-500 cursor-pointer" onClick={() => removeFileFromQueue(idx)} />
                    </div>
                  ))}
                </div>
                <button
                  onClick={processIngestion}
                  disabled={isUploading}
                  className="w-full py-2 bg-blue-600 text-white rounded-xl text-xs font-bold flex items-center justify-center gap-2 hover:bg-blue-700 transition-all"
                >
                  {isUploading ? "En cours..." : <><Play size={12}/> Indexer dans la base</>}
                </button>
              </div>
            )}


            {/* Déjà Indexés (Gris) */}
            {uploadedFiles.length > 0 && (
              <div className="pt-4 border-t border-slate-100">
                <p className="text-[10px] font-bold text-slate-400 uppercase mb-2">Base de données</p>
                <div className="space-y-1">
                  {uploadedFiles.map((f, i) => (
                    <div key={i} className="flex items-center gap-2 p-2 bg-slate-50 rounded-lg text-[10px] text-slate-500 italic">
                      <Database size={12} className="text-blue-400 shrink-0"/>
                      <span className="truncate flex-1">{f.name}</span>

                      {/* BOUTON TOUJOURS VISIBLE */}
                      <button
                        onClick={() => handleDeleteFile(f.name)}
                        className="p-1 text-slate-400 hover:text-red-500 transition-colors"
                        title="Supprimer de l'index"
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
          <div className="pt-4 border-t border-slate-100">
            <h3 className="text-xs font-bold uppercase text-slate-400 mb-3 tracking-wider">Modèle IA</h3>
            <select
              className="w-full p-2.5 bg-slate-50 border border-slate-200 rounded-xl text-sm focus:ring-2 focus:ring-blue-500 outline-none"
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

            <div className="mt-3 flex items-center gap-2 p-2.5 bg-slate-50 rounded-xl border border-slate-100">
              <input type="checkbox" id="rerank" checked={rerankEnabled} onChange={(e) => setRerankEnabled(e.target.checked)} className="accent-blue-600" />
              <label htmlFor="rerank" className="text-sm font-medium text-slate-600 cursor-pointer">Re-ranking activé</label>
            </div>
          </div>
        </div>
      </aside>

      {/* MAIN CONTENT */}
      <main className="flex-1 flex flex-col min-w-0 bg-white lg:bg-slate-50 relative">
        {/* HEADER */}
        <header className={`
          h-16 bg-white border-b border-slate-200 flex items-center transition-all duration-300 shadow-sm
          ${isSidebarOpen ? 'pl-16 lg:pl-8' : 'pl-16'}
        `}>
          <h1 className="font-semibold text-slate-700 truncate text-sm md:text-base">ASSISTANT POUR REPONDRE A VOS QUESTIONS</h1>
          <button onClick={clearChat} className="ml-auto mr-4 text-xs text-slate-400 hover:text-red-500">
            Effacer la discussion
          </button>
        </header>

        {/* ERREUR */}
        {error && (
          <div className="mx-4 mt-4 p-3 bg-red-50 border border-red-200 text-red-700 rounded-lg flex items-center justify-between text-xs animate-bounce">
            <span>{error}</span>
            <X size={14} className="cursor-pointer" onClick={() => setError(null)} />
          </div>
        )}

        {/* ZONE DE CHAT */}
        <section className="flex-1 overflow-y-auto p-4 md:p-8 space-y-6 custom-scrollbar">
          {messages.length === 0 && (
            <div className="h-full flex flex-col items-center justify-center text-center opacity-30">
              <Database size={60} className="mb-4 text-blue-600" />
              <p className="text-lg font-medium">Posez une question sur vos documents</p>
            </div>
          )}

          {messages.map((m) => (
            <div key={m.id} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'} animate-in fade-in slide-in-from-bottom-2`}>
             {/* <div className={`max-w-[90%] md:max-w-2xl p-4 rounded-2xl shadow-sm text-sm leading-relaxed
                ${m.role === 'user' ? 'bg-blue-600 text-white' : 'bg-white border border-slate-200'}`}>
                {m.content}*/}
              <div className={`max-w-[90%] md:max-w-2xl p-4 rounded-2xl shadow-sm text-sm leading-relaxed
                ${m.role === 'user' ? 'bg-blue-600 text-white' : 'bg-white border border-slate-200'}`}>
                <div className="flex items-start gap-3">
                  {/* Icône IA */}
                  {m.role === 'assistant' && (
                    <div className="mt-1 p-1 rounded-full bg-slate-100 shrink-0">
                      <Database size={16} className="text-blue-600" />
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
                          <span className="inline-block w-2 h-4 ml-1 bg-blue-400 animate-pulse align-middle" />
                        )}
                      </>
                    ) : (
                      <div className="whitespace-pre-wrap">{m.content}</div>
                    )}
                  </div>

                  {/* Bouton copier (assistant seulement, hors streaming) */}
                  {m.role === 'assistant' && m.id !== streamingId && m.content && (
                    <button
                      onClick={() => handleCopy(m.id, m.content)}
                      className="shrink-0 mt-1 p-1 rounded text-slate-300 hover:text-slate-500 transition-colors"
                      title="Copier la réponse"
                    >
                      {copiedId === m.id
                        ? <Check size={14} className="text-green-500" />
                        : <Copy size={14} />}
                    </button>
                  )}
                </div>

                {/* Sources avec score et pagination */}
                {m.sources && m.sources.length > 0 && (
                  <div className="mt-3 pt-3 border-t border-slate-100">
                    <div className="flex flex-wrap gap-1.5">
                      {(expandedSources.has(m.id) ? m.sources : m.sources.slice(0, 3)).map((source, idx) => {
                        const score = source.metadata?.score ?? source.score;
                        const pct = score != null ? Math.round(score * 100) : null;
                        return (
                          <div key={idx} className="flex items-center gap-1 bg-blue-50 text-blue-700 px-2 py-0.5 rounded-full text-[9px] font-bold">
                            <FileText size={9} />
                            <span>{source.metadata?.filename || source.metadata?.source || "Source"}</span>
                            {pct != null && (
                              <span className="text-blue-400 font-normal">{pct}%</span>
                            )}
                          </div>
                        );
                      })}
                    </div>
                    {m.sources.length > 3 && (
                      <button
                        onClick={() => toggleSources(m.id)}
                        className="mt-1.5 text-[9px] text-blue-500 hover:text-blue-700 font-medium"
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
              <div className="bg-white border border-slate-200 p-4 rounded-2xl flex gap-2 items-center text-slate-400 text-xs">
                <span className="flex gap-1"><span className="w-1 h-1 bg-slate-400 rounded-full animate-bounce"></span><span className="w-1 h-1 bg-slate-400 rounded-full animate-bounce [animation-delay:0.2s]"></span><span className="w-1 h-1 bg-slate-400 rounded-full animate-bounce [animation-delay:0.4s]"></span></span>
                Analyse en cours...
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </section>

        {/* FOOTER / INPUT */}
        <footer className="p-4 bg-white border-t border-slate-200">
          <div className="max-w-4xl mx-auto flex gap-2 items-center bg-slate-100 p-2 rounded-2xl border border-slate-200 focus-within:ring-2 focus-within:ring-blue-400 transition-all">
            <textarea
              ref={textareaRef}
              className="flex-1 p-2 bg-transparent outline-none text-sm resize-none max-h-32"
              placeholder="Écrivez votre message..."
              rows="1"
              value={input}
              onChange={(e) => {
                setInput(e.target.value);
                e.target.style.height = 'auto';
                e.target.style.height = `${e.target.scrollHeight}px`;
              }}
              onKeyDown={(e) => {
                if(e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  handleSendMessage();
                }
              }}
            />
            {isTyping ? (
              <button
                onClick={handleStop}
                className="p-3 bg-red-500 text-white rounded-xl hover:bg-red-600 active:scale-95 transition-all"
                title="Arrêter la génération"
              >
                <Square size={18} />
              </button>
            ) : (
              <button
                onClick={handleSendMessage}
                disabled={!input.trim()}
                className="p-3 bg-blue-600 text-white rounded-xl hover:bg-blue-700 active:scale-95 transition-all disabled:opacity-50"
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
