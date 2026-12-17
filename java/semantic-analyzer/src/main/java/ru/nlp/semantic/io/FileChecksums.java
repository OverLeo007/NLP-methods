package ru.nlp.semantic.io;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;

import lombok.AccessLevel;
import lombok.NoArgsConstructor;

/** Контроль целостности файлов моделей и исходных данных. */
@NoArgsConstructor(access = AccessLevel.PRIVATE)
public final class FileChecksums {

    /** Вычисляет SHA-256 потоково, без размещения всего файла в памяти. */
    public static String hash(Path path) throws IOException {
        var digest = sha256();

        try (var input = Files.newInputStream(path)) {
            byte[] buffer = new byte[65536];
            int length;

            while ((length = input.read(buffer)) != -1) {
                digest.update(buffer, 0, length);
            }
        }

        return HexFormat.of().formatHex(digest.digest());
    }

    /** Вычисляет SHA-256 загруженной страницы по исходным байтам. */
    public static String hash(byte[] bytes) {
        return HexFormat.of().formatHex(sha256().digest(bytes));
    }

    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException exception) {
            throw new IllegalStateException("SHA-256 недоступен", exception);
        }
    }
}
