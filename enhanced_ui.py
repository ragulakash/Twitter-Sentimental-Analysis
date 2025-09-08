from tkinter import *
from tkinter import ttk, messagebox
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
import PreProcess
import MultinomialNaiveBayes
import MultinomialLogisitcRegression
import BinaryLogisticRegression
import DecisionTreeClassifier
import LinearSupportVectorClassifier
import RandomForestClassifier
import ExtraTreeClassifier
import LinearClassifier
import random
import threading
import time

class TwitterSentimentAnalyzer:
    def __init__(self):
        self.root = Tk()
        self.root.title("Twitter Sentiment Analysis Engine")
        self.root.geometry("1100x720")
        self.root.configure(bg="#0f172a")
        
        # Color scheme
        # Professional limited palette (4-5 colors)
        self.colors = {
            'bg': "#0f172a",          # slate-900
            'surface': "#111827",     # gray-900
            'muted': "#1f2937",       # gray-800
            'fg': "#e5e7eb",          # gray-200
            'accent': "#38bdf8",      # sky-400
            'accent_emph': "#0284c7",  # sky-600
            'success': "#10b981",     # emerald-500
            'error': "#ef4444"        # red-500
        }

        # ttk style theme setup
        self.style = ttk.Style()
        try:
            self.style.theme_use('clam')
        except:
            pass

        self.style.configure('TFrame', background=self.colors['bg'])
        self.style.configure('Surface.TFrame', background=self.colors['surface'])
        self.style.configure('Muted.TFrame', background=self.colors['muted'])
        self.style.configure('TLabel', background=self.colors['bg'], foreground=self.colors['fg'])
        self.style.configure('Header.TLabel', font=("Segoe UI", 18, "bold"), foreground=self.colors['accent'])
        self.style.configure('SubHeader.TLabel', font=("Segoe UI", 10), foreground=self.colors['fg'])
        self.style.configure('Section.TLabelframe', background=self.colors['surface'], foreground=self.colors['accent'] , borderwidth=1)
        self.style.configure('Section.TLabelframe.Label', background=self.colors['surface'], foreground=self.colors['accent'], font=("Segoe UI", 11, "bold"))
        self.style.configure('TButton', font=("Segoe UI", 10, "bold"))
        self.style.map('TButton', background=[('active', self.colors['accent'])])
        self.style.configure('Accent.TButton', foreground="#ffffff")
        self.style.configure('Good.TButton', background=self.colors['success'], foreground="#ffffff")
        self.style.configure('Danger.TButton', background=self.colors['error'], foreground="#ffffff")
        self.style.configure('TNotebook', background=self.colors['surface'])
        self.style.configure('TNotebook.Tab', background=self.colors['muted'], foreground=self.colors['fg'], padding=(10, 6))
        self.style.map('TNotebook.Tab', background=[('selected', self.colors['surface'])])
        
        self.datasets = {
            'Original': 'Train.csv',
            'Training': 'twitter_training.csv',
            'Validation': 'twitter_validation.csv'
        }
        
        self.current_dataset = 'Original'
        self.setup_ui()
        
    def setup_ui(self):
        # Main container
        main_frame = ttk.Frame(self.root, style='TFrame')
        main_frame.pack(fill=BOTH, expand=True, padx=12, pady=12)
        
        # Header
        self.create_header(main_frame)
        
        # Control panel
        self.create_control_panel(main_frame)
        
        # Results area
        self.create_results_area(main_frame)
        
        # Status bar
        self.create_status_bar(main_frame)
        
    def create_header(self, parent):
        header_frame = ttk.Frame(parent, style='TFrame')
        header_frame.pack(fill=X, pady=(0, 12))
        
        # Title
        title_label = ttk.Label(header_frame, text="Twitter Sentiment Analysis", style='Header.TLabel')
        title_label.pack()
        
        # Subtitle
        subtitle_label = ttk.Label(header_frame, text="Multi-model analysis across curated datasets", style='SubHeader.TLabel')
        subtitle_label.pack()
        
    def create_control_panel(self, parent):
        control_frame = ttk.Frame(parent, style='Surface.TFrame')
        control_frame.pack(fill=X, pady=(0, 12))
        
        # Dataset selection
        dataset_frame = ttk.Labelframe(control_frame, text="Dataset Selection", style='Section.TLabelframe')
        dataset_frame.pack(fill=X, padx=10, pady=10)
        
        self.dataset_var = StringVar(value=self.current_dataset)
        for dataset in self.datasets.keys():
            ttk.Radiobutton(dataset_frame, text=dataset, variable=self.dataset_var, value=dataset,
                            command=self.on_dataset_change).pack(side=LEFT, padx=8, pady=6)
        
        # Analysis settings
        settings_frame = ttk.Labelframe(control_frame, text="Analysis Settings", style='Section.TLabelframe')
        settings_frame.pack(fill=X, padx=10, pady=10)
        
        # Number of tweets
        ttk.Label(settings_frame, text="Number of tweets:").pack(side=LEFT, padx=(10, 6))
        
        self.tweet_count = Scale(settings_frame, from_=1, to=50, orient=HORIZONTAL,
                                bg=self.colors['surface'], fg=self.colors['fg'],
                                highlightbackground=self.colors['muted'],
                                troughcolor=self.colors['bg'], length=180)
        self.tweet_count.pack(side=LEFT, padx=6)
        self.tweet_count.set(10)
        
        # Analysis type
        ttk.Label(settings_frame, text="Analysis type:").pack(side=LEFT, padx=(16, 6))
        
        self.analysis_var = StringVar(value="random")
        analysis_types = [("Random", "random"), ("Positive", "positive"), 
                         ("Negative", "negative"), ("Neutral", "neutral")]
        
        for text, value in analysis_types:
            ttk.Radiobutton(settings_frame, text=text, variable=self.analysis_var, value=value).pack(side=LEFT, padx=6)
        
        # Action buttons
        button_frame = ttk.Frame(control_frame, style='Surface.TFrame')
        button_frame.pack(fill=X, padx=10, pady=10)
        
        self.analyze_btn = ttk.Button(button_frame, text="Start analysis", command=self.start_analysis, style='Good.TButton')
        self.analyze_btn.pack(side=LEFT, padx=6)
        
        self.clear_btn = ttk.Button(button_frame, text="Clear results", command=self.clear_results, style='Danger.TButton')
        self.clear_btn.pack(side=LEFT, padx=6)
        
    def create_results_area(self, parent):
        results_frame = ttk.Labelframe(parent, text="Analysis Results", style='Section.TLabelframe')
        results_frame.pack(fill=BOTH, expand=True, pady=(0, 12))
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(results_frame)
        self.notebook.pack(fill=BOTH, expand=True, padx=10, pady=10)
        
        # Results tab
        self.results_tab = Frame(self.notebook, bg=self.colors['bg'])
        self.notebook.add(self.results_tab, text="Results")
        
        # Create text widget with scrollbar
        self.results_text = Text(self.results_tab, bg=self.colors['bg'], fg=self.colors['fg'],
                                font=("Consolas", 10), wrap=WORD, state=DISABLED, relief=FLAT, insertbackground=self.colors['fg'])
        
        scrollbar = Scrollbar(self.results_tab, command=self.results_text.yview, troughcolor=self.colors['muted'])
        self.results_text.configure(yscrollcommand=scrollbar.set)
        
        self.results_text.pack(side=LEFT, fill=BOTH, expand=True)
        scrollbar.pack(side=RIGHT, fill=Y)
        
        # Statistics tab
        self.stats_tab = Frame(self.notebook, bg=self.colors['bg'])
        self.notebook.add(self.stats_tab, text="Statistics")
        
        self.stats_text = Text(self.stats_tab, bg=self.colors['bg'], fg=self.colors['fg'],
                              font=("Consolas", 10), wrap=WORD, state=DISABLED, relief=FLAT, insertbackground=self.colors['fg'])
        self.stats_text.pack(fill=BOTH, expand=True, padx=10, pady=10)
        
    def create_status_bar(self, parent):
        self.status_var = StringVar(value="Ready")
        status_bar_frame = ttk.Frame(parent, style='Muted.TFrame')
        status_bar_frame.pack(fill=X, side=BOTTOM)
        status_bar = Label(status_bar_frame, textvariable=self.status_var,
                           bg=self.colors['muted'], fg=self.colors['fg'],
                           font=("Segoe UI", 9), anchor=W)
        status_bar.pack(fill=X)
        
    def on_dataset_change(self):
        self.current_dataset = self.dataset_var.get()
        self.status_var.set(f"Dataset changed to: {self.current_dataset}")
        
    def get_tweets_from_dataset(self, num_tweets, analysis_type):
        try:
            dataset_path = self.datasets[self.current_dataset]
            datafile = pd.read_csv(dataset_path, sep=',', encoding="utf-8")
            
            if self.current_dataset == 'Original':
                # Original dataset format
                if analysis_type == "random":
                    tweets = datafile.sample(n=min(num_tweets, len(datafile)))
                    return tweets['sentence'].tolist()
                elif analysis_type == "positive":
                    filtered = datafile[datafile['label'] == 1]
                    tweets = filtered.sample(n=min(num_tweets, len(filtered)))
                    return tweets['sentence'].tolist()
                elif analysis_type == "negative":
                    filtered = datafile[datafile['label'] == 0]
                    tweets = filtered.sample(n=min(num_tweets, len(filtered)))
                    return tweets['sentence'].tolist()
            else:
                # New dataset format
                if analysis_type == "random":
                    tweets = datafile.sample(n=min(num_tweets, len(datafile)))
                    return tweets.iloc[:, -1].tolist()  # Last column contains text
                elif analysis_type == "positive":
                    filtered = datafile[datafile.iloc[:, -2] == 'Positive']
                    tweets = filtered.sample(n=min(num_tweets, len(filtered)))
                    return tweets.iloc[:, -1].tolist()
                elif analysis_type == "negative":
                    filtered = datafile[datafile.iloc[:, -2] == 'Negative']
                    tweets = filtered.sample(n=min(num_tweets, len(filtered)))
                    return tweets.iloc[:, -1].tolist()
                elif analysis_type == "neutral":
                    filtered = datafile[datafile.iloc[:, -2] == 'Neutral']
                    tweets = filtered.sample(n=min(num_tweets, len(filtered)))
                    return tweets.iloc[:, -1].tolist()
                    
        except Exception as e:
            messagebox.showerror("Error", f"Error reading dataset: {str(e)}")
            return []
            
    def start_analysis(self):
        # Disable button during analysis
        self.analyze_btn.config(state=DISABLED, text="⏳ Analyzing...")
        self.status_var.set("Starting analysis...")
        
        # Run analysis in separate thread
        thread = threading.Thread(target=self.run_analysis)
        thread.daemon = True
        thread.start()
        
    def run_analysis(self):
        try:
            num_tweets = self.tweet_count.get()
            analysis_type = self.analysis_var.get()
            
            self.status_var.set("Loading dataset…")
            tweets_text = self.get_tweets_from_dataset(num_tweets, analysis_type)
            
            if not tweets_text:
                self.status_var.set("No tweets found!")
                return
                
            self.status_var.set("Processing data…")
            
            # Load and process training data
            dataset_path = self.datasets[self.current_dataset]
            datafile = pd.read_csv(dataset_path, sep=',', encoding="utf-8")
            
            if self.current_dataset == 'Original':
                x = self.process_data(datafile)
                y = datafile['label']
            else:
                # For new datasets, use the sentiment column
                x = self.process_data_new_format(datafile)
                y = datafile.iloc[:, -2]  # Second last column is sentiment
            
            x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3)
            
            self.status_var.set("Training models…")
            
            vector = CountVectorizer()
            vector.fit(x_train)
            x_train_vft = vector.transform(x_train)
            x_test_vft = vector.transform(x_test)
            
            # Clear previous results
            self.results_text.config(state=NORMAL)
            self.results_text.delete(1.0, END)
            
            # Display analysis info
            self.results_text.insert(END, f"ANALYSIS REPORT\n")
            self.results_text.insert(END, f"{'='*60}\n")
            self.results_text.insert(END, f"Dataset: {self.current_dataset}\n")
            self.results_text.insert(END, f"Analysis Type: {analysis_type.title()}\n")
            self.results_text.insert(END, f"Number of Tweets: {num_tweets}\n")
            self.results_text.insert(END, f"Total Dataset Size: {len(datafile):,} tweets\n")
            self.results_text.insert(END, f"{'='*60}\n\n")
            
            # Analyze each tweet
            for i, tweet in enumerate(tweets_text, 1):
                self.status_var.set(f"Analyzing tweet {i}/{len(tweets_text)}…")
                
                processed_tweet = PreProcess.pre_processing(tweet)
                tweet_text = f"Tweet {i}: {tweet[:100]}{'...' if len(tweet) > 100 else ''}\n"
                self.results_text.insert(END, tweet_text, "tweet")
                
                tweet_vec = [processed_tweet]
                vec = vector.transform(tweet_vec)
                
                self.results_text.insert(END, "\nSENTIMENT ANALYSIS RESULTS:\n")
                
                # Run all algorithms
                algorithms = [
                    ("Multinomial Naive Bayes", MultinomialNaiveBayes.MultinomialNBAlgo),
                    ("Multinomial Logistic Regression", MultinomialLogisitcRegression.MultinomialLRAlgo),
                    ("Binary Logistic Regression", BinaryLogisticRegression.BinomialLRAlgo),
                    ("Linear Classifier", LinearClassifier.LinearClassifierAlgo),
                    ("Linear Support Vector Classifier", LinearSupportVectorClassifier.LinearSupportVectorClassifierAlgo),
                    ("Decision Tree Classifier", DecisionTreeClassifier.DecisionTreeClassifierAlgo),
                    ("Random Forest Classifier", RandomForestClassifier.RandomForestClassifierAlgo),
                    ("Extra Trees Classifier", ExtraTreeClassifier.ExtraTreesClassifierAlgo)
                ]
                
                for name, algo in algorithms:
                    try:
                        temp = algo(x_train_vft, y_train, x_test_vft, y_test, vec)
                        self.results_text.insert(END, f"{name}: {temp}\n")
                    except Exception as e:
                        self.results_text.insert(END, f"{name}: Error - {str(e)[:50]}\n")
                
                self.results_text.insert(END, f"{'='*60}\n\n")
                
                # Update UI
                self.results_text.see(END)
                self.root.update()
                
            self.status_var.set("Analysis completed successfully")
            
            # Update statistics
            self.update_statistics(datafile, tweets_text)
            
        except Exception as e:
            messagebox.showerror("Error", f"Analysis failed: {str(e)}")
            self.status_var.set("Analysis failed")
        finally:
            self.analyze_btn.config(state=NORMAL, text="Start analysis")
            
    def process_data(self, data):
        temp = []
        for text in data['sentence']:
            text = PreProcess.pre_processing(text)
            temp.append(text)
        return temp
        
    def process_data_new_format(self, data):
        temp = []
        for text in data.iloc[:, -1]:  # Last column contains text
            text = PreProcess.pre_processing(text)
            temp.append(text)
        return temp
        
    def update_statistics(self, datafile, analyzed_tweets):
        self.stats_text.config(state=NORMAL)
        self.stats_text.delete(1.0, END)
        
        self.stats_text.insert(END, f"📊 DATASET STATISTICS\n")
        self.stats_text.insert(END, f"{'='*50}\n\n")
        
        if self.current_dataset == 'Original':
            total_tweets = len(datafile)
            positive_tweets = len(datafile[datafile['label'] == 1])
            negative_tweets = len(datafile[datafile['label'] == 0])
            
            self.stats_text.insert(END, f"Total Tweets: {total_tweets:,}\n")
            self.stats_text.insert(END, f"Positive Tweets: {positive_tweets:,} ({positive_tweets/total_tweets*100:.1f}%)\n")
            self.stats_text.insert(END, f"Negative Tweets: {negative_tweets:,} ({negative_tweets/total_tweets*100:.1f}%)\n")
        else:
            total_tweets = len(datafile)
            sentiment_counts = datafile.iloc[:, -2].value_counts()
            
            self.stats_text.insert(END, f"Total Tweets: {total_tweets:,}\n")
            for sentiment, count in sentiment_counts.items():
                percentage = count/total_tweets*100
                self.stats_text.insert(END, f"{sentiment} Tweets: {count:,} ({percentage:.1f}%)\n")
        
        self.stats_text.insert(END, f"\nAnalyzed Tweets: {len(analyzed_tweets)}\n")
        self.stats_text.insert(END, f"Analysis Type: {self.analysis_var.get().title()}\n")
        
        self.stats_text.config(state=DISABLED)
        
    def clear_results(self):
        self.results_text.config(state=NORMAL)
        self.results_text.delete(1.0, END)
        self.results_text.config(state=DISABLED)
        
        self.stats_text.config(state=NORMAL)
        self.stats_text.delete(1.0, END)
        self.stats_text.config(state=DISABLED)
        
        self.status_var.set("Results cleared")
        
    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    app = TwitterSentimentAnalyzer()
    app.run()


