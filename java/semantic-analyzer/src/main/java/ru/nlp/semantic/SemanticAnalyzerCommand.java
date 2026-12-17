package ru.nlp.semantic;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.stream.Collectors;

import org.springframework.stereotype.Component;

import com.fasterxml.jackson.databind.ObjectMapper;

import ru.nlp.semantic.exception.InvalidInputException;
import ru.nlp.semantic.generation.TemplateGenerator;
import ru.nlp.semantic.model.Algorithm;
import ru.nlp.semantic.model.BackendRegistry;
import ru.nlp.semantic.model.base.backend.ModelBackend;
import ru.nlp.semantic.model.base.dto.TrainingSummary;
import ru.nlp.semantic.model.cnn.dto.CnnParameters;
import ru.nlp.semantic.model.lsa.dto.LsaParameters;
import ru.nlp.semantic.model.lstm.dto.LstmObjective;
import ru.nlp.semantic.model.lstm.dto.LstmParameters;
import ru.nlp.semantic.model.shared.training.PairSampling;
import ru.nlp.semantic.model.word2vec.dto.Word2VecParameters;
import ru.nlp.semantic.preprocessing.TextPreprocessor;
import ru.nlp.semantic.search.dto.SearchResult;

import lombok.Getter;
import lombok.RequiredArgsConstructor;
import picocli.CommandLine.Command;
import picocli.CommandLine.Mixin;
import picocli.CommandLine.Model.CommandSpec;
import picocli.CommandLine.Option;
import picocli.CommandLine.ScopeType;
import picocli.CommandLine.Spec;

/** Корневая команда нормализации, обучения, поиска и шаблонной генерации. */
@Component
@Command(
        name = "semantic-analyzer",
        mixinStandardHelpOptions = true,
        description = "Семантический анализ документов: Word2Vec, LSA, CNN и LSTM.",
        subcommands = {SemanticAnalyzerCommand.TrainCommand.class, SemanticAnalyzerCommand.SearchCommand.class,
                SemanticAnalyzerCommand.GenerateCommand.class, PrepareRiaCommand.class,
                EvaluateCommand.class, ChatCommand.class, PrepareQwenCommand.class, PrepareCommand.class},
        version = "SemanticAnalyzer 0.1.0"
)
@RequiredArgsConstructor
public class SemanticAnalyzerCommand implements Callable<Integer> {

    private final TextPreprocessor preprocessor;

    @Spec
    private CommandSpec specification;

    /** Показывает, включён ли подробный вывод для текущего вызова CLI. */
    @Getter
    @Option(
            names = {"-v", "--verbose"},
            scope = ScopeType.INHERIT,
            description = "Включить логи и прогресс в stderr."
    )
    private boolean verbose;

    @Option(names = "--text", description = "Текст для проверки нормализации и Snowball.")
    private String text;

    /** Показывает нормализованные токены или справку по командам. */
    @Override
    public Integer call() {

        if (text == null) {
            specification.commandLine().usage(specification.commandLine().getOut());
        } else {
            preprocessor.tokens(text).forEach(specification.commandLine().getOut()::println);
        }

        return 0;
    }

    /** Обучение выбранного анализатора на корпусе. */
    @Component
    @Command(
            name = "train",
            mixinStandardHelpOptions = true,
            showDefaultValues = true,
            description = "Обучить выбранный анализатор и сохранить модель в новый каталог."
    )
    @RequiredArgsConstructor
    public static class TrainCommand implements Callable<Integer> {

        private final ModelBackend<Word2VecParameters> word2VecBackend;

        private final ModelBackend<LsaParameters> lsaBackend;

        private final ModelBackend<CnnParameters> cnnBackend;

        private final ModelBackend<LstmParameters> lstmBackend;

        private final ObjectMapper jsonMapper;

        @Spec
        private CommandSpec specification;

        @Option(names = "--input", required = true, description = "ZIP РИА, JSONL, CSV или папка TXT.")
        private Path input;

        @Option(names = "--output", required = true, description = "Новый каталог для модели.")
        private Path output;

        @Option(names = "--algorithm", defaultValue = "word2vec", description = "Алгоритм: ${COMPLETION-CANDIDATES}.")
        private Algorithm algorithm;

        @Option(
                names = "--max-features",
                defaultValue = "20000",
                description = "Лимит словаря LSA/CNN/LSTM по частоте."
        )
        private int maxFeatures;

        @Option(names = "--limit", defaultValue = "1000", description = "Лимит уникальных документов.")
        private int limit;

        @Option(
                names = "--dimensions",
                defaultValue = "50",
                description = "Размерность embeddings или число LSA-компонент."
        )
        private int dimensions;

        @Option(names = "--epochs", defaultValue = "3", description = "Количество эпох Word2Vec/CNN/LSTM.")
        private int epochs;

        @Option(names = "--min-count", defaultValue = "2", description = "Минимальная частота слова Word2Vec/CNN/LSTM.")
        private int minCount;

        @Option(names = "--window", defaultValue = "5", description = "Окно Word2Vec.")
        private int window;

        @Option(names = "--seed", defaultValue = "42", description = "Seed обучения Word2Vec/CNN/LSTM.")
        private long seed;

        @Option(names = "--workers", defaultValue = "1", description = "Потоки обучения и ND4J.")
        private int workers;

        @Option(
                names = "--seq2seq",
                description = "Обучить LSTM восстанавливать токены. По умолчанию LSTM обучается поиску."
        )
        private boolean seq2seq;

        @Mixin
        private final NetworkOptions networkOptions = new NetworkOptions();

        /** Выводит итог обучения в JSON; сообщения прогресса идут в stderr. */
        @Override
        public Integer call() throws Exception {
            requireAlgorithms(
                    Set.of(Algorithm.word2vec, Algorithm.cnn, Algorithm.lstm),
                    "--epochs",
                    "--min-count",
                    "--seed"
            );
            requireAlgorithms(Set.of(Algorithm.lsa, Algorithm.cnn, Algorithm.lstm), "--max-features");
            requireAlgorithms(Set.of(Algorithm.word2vec), "--window");
            requireAlgorithms(Set.of(Algorithm.lstm), "--seq2seq");
            requireAlgorithms(Set.of(Algorithm.cnn), NetworkOptions.CNN_ONLY);
            requireAlgorithms(
                    Set.of(Algorithm.cnn, Algorithm.lstm),
                    "--embedding-dimensions",
                    "--max-length",
                    "--batch-size",
                    "--learning-rate"
            );
            // Композиция типизированных параметров находится только на границе CLI.
            TrainingSummary result = switch (algorithm) {
                case lsa -> lsaBackend.train(input, output, limit, new LsaParameters(dimensions, maxFeatures, workers));
                case word2vec -> word2VecBackend.train(
                        input,
                        output,
                        limit,
                        new Word2VecParameters(dimensions, epochs, minCount, window, seed, workers)
                );
                case lstm -> lstmBackend.train(
                        input,
                        output,
                        limit,
                        new LstmParameters(
                                dimensions,
                                networkOptions.embeddingDimensions,
                                networkOptions.maxLength,
                                maxFeatures,
                                minCount,
                                networkOptions.batchSize,
                                epochs,
                                networkOptions.learningRate,
                                seed,
                                workers,
                                seq2seq ? LstmObjective.seq2seq : LstmObjective.retrieval
                        )
                );
                case cnn -> cnnBackend.train(
                        input,
                        output,
                        limit,
                        networkOptions.parameters(dimensions, maxFeatures, minCount, epochs, seed, workers)
                );
            };
            specification
                    .commandLine()
                    .getOut()
                    .println(jsonMapper.writerWithDefaultPrettyPrinter().writeValueAsString(result));

            return 0;
        }

        private void requireAlgorithms(Set<Algorithm> allowed, String... options) {
            for (String option : options) {
                if (
                    !allowed.contains(algorithm)
                            && specification.commandLine().getParseResult().hasMatchedOption(option)
                ) {
                    throw new InvalidInputException(
                            option + " относится только к " + allowed.stream().sorted()
                                    .map(Algorithm::displayName).collect(Collectors.joining(", "))
                    );
                }
            }
        }
    }

    private static final class NetworkOptions {

        private static final String[] CNN_ONLY = {"--filters", "--kernel-size", "--temperature",
                "--validation-fraction", "--pair-sampling"};

        @Option(names = "--embedding-dimensions", defaultValue = "32", description = "CNN/LSTM: размер вектора слова.")
        private int embeddingDimensions;

        @Option(names = "--filters", defaultValue = "32", description = "CNN: число свёрточных фильтров.")
        private int filters;

        @Option(names = "--kernel-size", defaultValue = "3", description = "CNN: нечётная ширина свёртки.")
        private int kernelSize;

        @Option(
                names = "--max-length",
                defaultValue = "96",
                description = "CNN/LSTM: предел токенов фрагмента и поиска."
        )
        private int maxLength;

        @Option(
                names = "--batch-size",
                defaultValue = "16",
                description = "CNN/LSTM: документов в пакете."
        )
        private int batchSize;

        @Option(names = "--learning-rate", defaultValue = "0.003", description = "CNN/LSTM: скорость Adam.")
        private double learningRate;

        @Option(names = "--temperature", defaultValue = "0.1", description = "CNN: температура NT-Xent.")
        private double temperature;

        @Option(
                names = "--validation-fraction",
                defaultValue = "0",
                description = "CNN: доля отложенных документов для выбора эпохи, от 0 до 0.5."
        )
        private double validationFraction;

        @Option(
                names = "--pair-sampling",
                defaultValue = "symmetric",
                description = "CNN: выбор положительных пар: ${COMPLETION-CANDIDATES}."
        )
        private PairSampling pairSampling;

        private CnnParameters parameters(
                int dimensions,
                int maxFeatures,
                int minCount,
                int epochs,
                long seed,
                int workers
        ) {
            return CnnParameters.builder()
                    .dimensions(dimensions)
                    .embeddingDimensions(embeddingDimensions)
                    .filters(filters)
                    .kernelSize(kernelSize)
                    .maxLength(maxLength)
                    .maxFeatures(maxFeatures)
                    .minCount(minCount)
                    .batchSize(batchSize)
                    .epochs(epochs)
                    .learningRate(learningRate)
                    .temperature(temperature)
                    .seed(seed)
                    .workers(workers)
                    .validationFraction(validationFraction)
                    .pairSampling(pairSampling)
                    .build();
        }
    }

    /** Поиск по сохранённой модели без повторного обучения. */
    @Component
    @Command(
            name = "search",
            mixinStandardHelpOptions = true,
            showDefaultValues = true,
            description = "Найти документы по текстовому запросу."
    )
    @RequiredArgsConstructor
    public static class SearchCommand implements Callable<Integer> {

        private final BackendRegistry backends;

        private final ObjectMapper jsonMapper;

        @Spec
        private CommandSpec specification;

        @Mixin
        private final QueryOptions options = new QueryOptions();

        @Option(names = "--top", defaultValue = "5", description = "Количество результатов.")
        private int top;

        /** Выводит результаты, cosine и покрытие запроса в JSON. */
        @Override
        public Integer call() throws Exception {
            var result = options.search(backends, top);
            specification
                    .commandLine()
                    .getOut()
                    .println(jsonMapper.writerWithDefaultPrettyPrinter().writeValueAsString(result));

            return 0;
        }
    }

    /** Ответ по первому документу в выдаче выбранного анализатора. */
    @Component
    @Command(
            name = "generate",
            mixinStandardHelpOptions = true,
            showDefaultValues = true,
            description = "Сформировать ответ по шаблону с цитатой из первого найденного документа."
    )
    @RequiredArgsConstructor
    public static class GenerateCommand implements Callable<Integer> {

        private final BackendRegistry backends;

        @Spec
        private CommandSpec specification;

        @Mixin
        private final QueryOptions options = new QueryOptions();

        /** Выводит текст ответа или сообщение о пустой выдаче. */
        @Override
        public Integer call() throws IOException {
            var result = options.search(backends, 1);
            specification.commandLine().getOut().println(TemplateGenerator.generate(options.query, result));

            return 0;
        }
    }

    private static final class QueryOptions {

        @Option(names = "--model", required = true, description = "Каталог сохранённой модели.")
        private Path model;

        @Option(names = "--algorithm", defaultValue = "word2vec", description = "Алгоритм: ${COMPLETION-CANDIDATES}.")
        private Algorithm algorithm;

        @Option(names = "--query", required = true, description = "Текст запроса.")
        private String query;

        @Option(names = "--hybrid", description = "Объединить векторную выдачу с BM25 по корпусу модели.")
        private boolean hybrid;

        private SearchResult search(BackendRegistry backends, int top) throws IOException {
            var session = backends.require(algorithm).open(model);

            if (hybrid) {
                session = session.withBm25();
            }

            return session.search(query, top);
        }
    }
}
